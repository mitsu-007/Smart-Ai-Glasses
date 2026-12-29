from pathlib import Path
from ultralytics import YOLO

import socket
import cv2
import numpy as np
import requests
import time
import threading
from concurrent.futures import ThreadPoolExecutor

from database import create_database
from face_recognition_module import FaceRecognizer
from config import (
    BACKEND_URL,
    CAMERA_CAPTURE_PATH,
    CAMERA_CONNECT_TIMEOUT,
    CAMERA_MDNS_NAME,
    CAMERA_READ_TIMEOUT,
    CAMERA_STATUS_PATH,
    CAMERA_URL,
    MAX_CAMERA_FAILURES,
    CAMERA_SOURCE,
    WEBCAM_INDEX,
    PHONE_CAMERA_URL,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

YOLO_MODEL_PATH = BASE_DIR / "yolo11n.pt"


# ============================================================
# SETTINGS
# ============================================================

MIN_CONFIDENCE = 0.65

# Face recognition every N frames
FACE_CHECK_INTERVAL = 15

# Number of face confirmations required
REQUIRED_FACE_CONFIRMATIONS = 1


# ============================================================
# SPEECH / ANNOUNCEMENT CONTROL
# ============================================================

# IMPORTANT:
# Minimum time between ANY two announcements.
#
# This prevents:
#
# "Chair is on your left"
# "Bottle is on your right"
# "Cup is in front of you"
#
# from being sent continuously and overlapping.
#
GLOBAL_ANNOUNCEMENT_DELAY = 3.0


# Same object repeat protection
OBJECT_REPEAT_DELAY = 5.0


# Object must be detected this many times before announcing
OBJECT_CONFIRMATIONS_REQUIRED = 2


# ============================================================
# ESP32-CAM (still photos - no video stream)
# ============================================================
# All network addresses live in config.py - nothing is hardcoded
# here. The camera is found by its mDNS name (esp32cam.local),
# so this works on any Wi-Fi. If mDNS fails, the local network
# is scanned for the camera. See config.py to change the address.


# ============================================================
# IMPORTANT OBJECT FILTER
# ============================================================

USE_IMPORTANT_OBJECT_FILTER = False

IMPORTANT_OBJECTS = {
    "car",
    "bus",
    "truck",
    "bicycle",
    "motorcycle",
    "chair",
    "bench",
    "bottle",
    "cup",
    "cell phone",
    "backpack",
    "dog",
    "cat",
    "traffic light",
    "stop sign",
    "bed",
    "couch",
    "dining table",
    "toilet",
    "sink",
    "door"
}



# ============================================================
# FINDING THE ESP32-CAM (no IP to type)
# ============================================================
# 1. Try the mDNS name from config.py (esp32cam.local).
# 2. Try the CAMERA_URL from config.py (in case it was set to an IP).
# 3. Scan this Wi-Fi network for a camera whose /status page
#    mentions esp32cam.


def _local_subnet_prefix():

    """Return this machine's /24 subnet prefix."""

    try:

        sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        # No packet is sent. This only asks the OS which network
        # interface would be used to reach the internet.
        sock.connect(("8.8.8.8", 80))

        local_ip = sock.getsockname()[0]

        sock.close()

        return ".".join(local_ip.split(".")[:3]) + "."

    except Exception:

        return None


def _is_esp32cam(base_url):

    """True if base_url answers /status and mentions esp32cam."""

    try:

        response = requests.get(
            base_url + CAMERA_STATUS_PATH,
            timeout=1.5
        )

        return (
            response.status_code == 200
            and "esp32cam" in response.text.lower()
        )

    except requests.exceptions.RequestException:

        return False


def _scan_subnet_for_camera():

    """Scan the local /24 for the ESP32-CAM. Returns a base URL or None."""

    prefix = _local_subnet_prefix()

    if prefix is None:

        return None

    candidates = [
        f"http://{prefix}{i}"
        for i in range(1, 255)
    ]

    with ThreadPoolExecutor(max_workers=50) as pool:

        for base_url, found in zip(
            candidates,
            pool.map(_is_esp32cam, candidates)
        ):

            if found:

                return base_url

    return None


def resolve_camera_base_url():

    """Find the ESP32-CAM. Returns a base URL (no path) or None."""

    mdns_base = f"http://{CAMERA_MDNS_NAME}.local"

    if _is_esp32cam(mdns_base):

        return mdns_base

    config_base = CAMERA_URL

    if config_base.endswith(CAMERA_CAPTURE_PATH):

        config_base = config_base[: -len(CAMERA_CAPTURE_PATH)]

    if (
        config_base != mdns_base
        and _is_esp32cam(config_base)
    ):

        return config_base

    return _scan_subnet_for_camera()


# ============================================================
# ESP32-CAMERA CLASS
# ============================================================

class ESP32Camera:

    """ESP32-CAM still-image camera.

    A background thread continuously asks the camera for a photo
    (GET /capture) and keeps only the newest one. The main loop
    reads the newest photo with read(). No video stream is used.
    """


    def __init__(self):

        self.session = requests.Session()

        self.url = None

        self.latest_frame = None

        self.running = False

        self.thread = None

        self.lock = threading.Lock()


    def isOpened(self):

        return (
            self.running
            and
            self.url is not None
        )


    def _decode_jpeg(self, data):

        try:

            image_array = np.frombuffer(
                data,
                dtype=np.uint8
            )

            return cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR
            )

        except Exception:

            return None


    def connect(self):

        self.release()

        print()
        print("==============================")
        print("Connecting to ESP32-CAM...")
        print("==============================")


        base_url = resolve_camera_base_url()


        if base_url is None:

            print()
            print("==============================")
            print(
                "ERROR: ESP32-CAM not found."
            )
            print("==============================")

            return False


        self.url = base_url + CAMERA_CAPTURE_PATH

        self.running = True

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True
        )

        self.thread.start()


        start_time = time.time()


        while (
            self.latest_frame is None
            and
            time.time() - start_time < 5
        ):

            time.sleep(0.02)


        if self.latest_frame is not None:

            print()
            print(
                "ESP32-CAM connected."
            )

            print(
                "Camera URL:",
                self.url
            )

            print(
                "Camera mode:",
                "still photos (ESP32-CAM)"
            )

            return True


        print(
            "Connected but no photo arrived."
        )

        self.release()

        return False


    def _capture_loop(self):

        while self.running:

            try:

                response = self.session.get(
                    self.url,
                    timeout=(
                        CAMERA_CONNECT_TIMEOUT,
                        CAMERA_READ_TIMEOUT
                    )
                )

                if (
                    response.status_code == 200
                    and response.content
                ):

                    frame = self._decode_jpeg(
                        response.content
                    )

                    if frame is not None:

                        with self.lock:

                            self.latest_frame = frame

                # A failed or bad photo is just skipped - the loop
                # keeps the last good photo and tries again.

            except requests.exceptions.RequestException:

                pass

            except Exception as error:

                print(
                    "Camera capture error:",
                    error
                )

            time.sleep(0.02)


    def read(self):

        with self.lock:

            if self.latest_frame is None:

                return False, None


            return (
                True,
                self.latest_frame.copy()
            )


    def release(self):

        self.running = False


        if self.thread is not None:

            self.thread.join(timeout=1)

            self.thread = None


        try:

            self.session.close()

        except Exception:

            pass


        self.session = requests.Session()

        self.url = None


        with self.lock:

            self.latest_frame = None


# ============================================================
# OPEN CAMERA
# ============================================================

class WebcamCamera:

    """Laptop/PC webcam or phone IP-camera stream (OpenCV).

    Same read()/isOpened()/release() interface as ESP32Camera,
    so the main loop does not care which camera is used.
    """

    def __init__(self, source):

        self.source = source
        self.capture = None

    def connect(self):

        print()
        print("==============================")
        print("Opening camera:", self.source)
        print("==============================")

        # CAP_DSHOW is the reliable Windows webcam backend
        if isinstance(self.source, int):
            self.capture = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not self.capture.isOpened():
                self.capture = cv2.VideoCapture(self.source)
        else:
            self.capture = cv2.VideoCapture(self.source)

        if self.capture is not None and self.capture.isOpened():
            print("Camera connected.")
            return True

        print("ERROR: camera could not be opened:", self.source)
        return False

    def isOpened(self):

        return self.capture is not None and self.capture.isOpened()

    def read(self):

        if self.capture is None:
            return False, None
        return self.capture.read()

    def release(self):

        if self.capture is not None:
            self.capture.release()
            self.capture = None


def open_camera():

    if CAMERA_SOURCE == "webcam":
        camera = WebcamCamera(WEBCAM_INDEX)
    elif CAMERA_SOURCE == "phone":
        camera = WebcamCamera(PHONE_CAMERA_URL)
    else:
        camera = ESP32Camera()

    if not camera.connect():

        return None

    return camera


# ============================================================
# OBJECT POSITION
# ============================================================

def get_object_position(
    x1,
    x2,
    frame_width
):

    center_x = (
        x1 + x2
    ) / 2


    left_limit = (
        frame_width / 3
    )


    right_limit = (
        frame_width * 2 / 3
    )


    if center_x < left_limit:

        return "left"


    elif center_x > right_limit:

        return "right"


    else:

        return "front"


# ============================================================
# OBJECT MESSAGE
# ============================================================

def create_object_message(
    object_name,
    position
):

    if position == "left":

        return (
            f"{object_name} is on your left"
        )


    elif position == "right":

        return (
            f"{object_name} is on your right"
        )


    return (
        f"{object_name} is in front of you"
    )


# ============================================================
# START
# ============================================================

print()
print("==============================")
print(" SMART GLASSES AI - MEMBER 2")
print("          macOS VERSION")
print("==============================")
print()


# ============================================================
# DATABASE
# ============================================================

print(
    "Checking face database..."
)


try:

    create_database()

    print(
        "Face database checked successfully."
    )


except Exception as error:

    print(
        "Database warning:",
        error
    )


# ============================================================
# LOAD YOLO
# ============================================================

print()
print(
    "Loading YOLO..."
)


print(
    "Model:",
    YOLO_MODEL_PATH
)


if not YOLO_MODEL_PATH.exists():

    print()
    print("==============================")
    print("ERROR: YOLO model not found.")
    print("==============================")


    print(
        "Expected:",
        YOLO_MODEL_PATH
    )


    print()


    print(
        "Put yolo11n.pt inside:"
    )


    print(
        BASE_DIR
    )


    raise SystemExit(1)


try:

    model = YOLO(
        str(YOLO_MODEL_PATH)
    )


    print(
        "YOLO loaded successfully."
    )


except Exception as error:

    print()
    print("==============================")
    print("ERROR: Could not load YOLO.")
    print(error)
    print("==============================")


    raise SystemExit(1)


# ============================================================
# LOAD FACE RECOGNITION
# ============================================================

print()
print(
    "Loading face recognition..."
)


try:

    face_recognizer = FaceRecognizer()


    print(
        "Face recognition loaded successfully."
    )


except Exception as error:

    print()
    print("==============================")
    print(
        "ERROR: Could not load "
        "face recognition."
    )
    print(error)
    print("==============================")


    raise SystemExit(1)


# ============================================================
# OPEN CAMERA
# ============================================================

camera = open_camera()


if camera is None:

    print()
    print(
        "Camera troubleshooting:"
    )


    print(
        "1. Check the ESP32-CAM is powered and on the same Wi-Fi."
    )


    print(
        "2. Open http://esp32cam.local in a browser - you should see a photo."
    )


    print(
        "3. Check the camera URL:"
    )


    print(
        CAMERA_URL
    )


    print(
        "4. Open the Serial Monitor (115200 baud) to see the camera IP."
    )


    print(
        "5. Press the reset button on the ESP32-CAM."
    )


    raise SystemExit(1)


print()
print("==============================")
print("SYSTEM READY")
print("==============================")


print(
    "Backend:",
    BACKEND_URL
)


print(
    "Camera:",
    camera.url
)


print(
    "Press Q to stop."
)


print()


# ============================================================
# VARIABLES
# ============================================================

frame_number = 0

latest_face_result = None

last_person_name = None

pending_person_name = None
pending_person_count = 0


# ============================================================
# OBJECT VARIABLES
# ============================================================

last_object_key = ""

last_object_sent_time = 0.0

pending_object_key = None

pending_object_count = 0


# ============================================================
# GLOBAL ANNOUNCEMENT VARIABLES
# ============================================================

last_announcement_time = 0.0

announcement_lock = threading.Lock()


# ============================================================
# CAMERA
# ============================================================

camera_failures = 0


# ============================================================
# SEND RESULT TO BACKEND
# ============================================================

def send_to_backend(
    detection_type,
    message,
    confidence,
    object_name=None,
    position=None,
    person_name=None,
    relation=None
):

    global last_announcement_time


    # ========================================================
    # GLOBAL ANNOUNCEMENT LOCK
    # ========================================================

    with announcement_lock:

        current_time = time.time()


        # ====================================================
        # GLOBAL SPEECH COOLDOWN
        # ====================================================

        time_since_last = (
            current_time
            -
            last_announcement_time
        )


        if (
            last_announcement_time > 0
            and
            time_since_last
            <
            GLOBAL_ANNOUNCEMENT_DELAY
        ):

            print()
            print(
                "Announcement blocked."
            )


            print(
                "Speech cooldown:",
                round(
                    GLOBAL_ANNOUNCEMENT_DELAY
                    -
                    time_since_last,
                    2
                ),
                "seconds"
            )


            return False


        # ====================================================
        # CREATE DATA
        # ====================================================

        data = {

            "type":
                detection_type,

            "message":
                message,

            "confidence":
                round(
                    float(confidence),
                    2
                )
        }


        if object_name is not None:

            data["object_name"] = (
                object_name
            )


        if position is not None:

            data["position"] = (
                position
            )


        if person_name is not None:

            # Backend expects "identity"
            data["identity"] = (
                person_name
            )


        if relation is not None:

            data["relation"] = (
                relation
            )


        # ====================================================
        # PRINT
        # ====================================================

        print()
        print("==============================")
        print("Sending to Backend:")
        print(data)
        print("==============================")


        # ====================================================
        # SEND
        # ====================================================

        try:

            response = requests.post(
                BACKEND_URL,
                json=data,
                timeout=3
            )


            print(
                "Backend status:",
                response.status_code
            )


            print(
                "Backend response:",
                response.text
            )


            success = (
                200
                <=
                response.status_code
                <
                300
            )


            # =================================================
            # START GLOBAL COOLDOWN
            # ONLY AFTER SUCCESSFUL BACKEND REQUEST
            # =================================================

            if success:

                last_announcement_time = (
                    time.time()
                )


            return success


        except requests.exceptions.ConnectionError:

            print()
            print(
                "ERROR: Cannot connect "
                "to Backend."
            )


            print(
                "Make sure Smart-Glasses-Backend "
                "is running on port 8000."
            )


            return False


        except requests.exceptions.Timeout:

            print(
                "ERROR: Backend timeout."
            )


            return False


        except requests.exceptions.RequestException as error:

            print(
                "Backend error:",
                error
            )


            return False


# ============================================================
# FACE RECOGNITION WORKER
# ============================================================

face_worker_lock = threading.Lock()

face_worker_event = threading.Event()

face_worker_stop = threading.Event()

face_worker_frame = None

face_worker_busy = False

face_worker_result = None

face_worker_result_id = 0

face_worker_consumed_id = 0


# ============================================================
# FACE WORKER
# ============================================================

def face_recognition_worker():

    global face_worker_frame
    global face_worker_busy
    global face_worker_result
    global face_worker_result_id


    while not face_worker_stop.is_set():

        face_worker_event.wait(
            timeout=0.2
        )


        if face_worker_stop.is_set():

            break


        with face_worker_lock:

            if face_worker_frame is None:

                face_worker_event.clear()

                continue


            frame_to_check = (
                face_worker_frame
            )


            face_worker_frame = None

            face_worker_busy = True

            face_worker_event.clear()


        try:

            print(
                "Checking face in background..."
            )


            face_height, face_width = (
                frame_to_check.shape[:2]
            )


            # =================================================
            # DOWNSCALE FACE FRAME
            # =================================================

            if face_width > 640:

                scale = (
                    640.0
                    /
                    float(face_width)
                )


                new_width = 640


                new_height = max(
                    1,
                    int(
                        face_height
                        *
                        scale
                    )
                )


                frame_for_face = cv2.resize(
                    frame_to_check,
                    (
                        new_width,
                        new_height
                    ),
                    interpolation=cv2.INTER_AREA
                )


            else:

                frame_for_face = (
                    frame_to_check
                )


            face_start_time = time.time()


            results_for_face = (
                face_recognizer.recognize(
                    frame_for_face
                )
            )


            face_elapsed = (
                time.time()
                -
                face_start_time
            )


            print(
                "Face recognition time:",
                round(
                    face_elapsed,
                    2
                ),
                "seconds"
            )


            if results_for_face:

                result_to_store = max(
                    results_for_face,
                    key=lambda result:
                    result.get(
                        "confidence",
                        0
                    )
                )


            else:

                result_to_store = None


        except Exception as error:

            print(
                "Face recognition error:",
                error
            )


            result_to_store = None


        with face_worker_lock:

            face_worker_result = (
                result_to_store
            )


            face_worker_result_id += 1

            face_worker_busy = False


# ============================================================
# REQUEST FACE CHECK
# ============================================================

def request_face_check(
    frame,
    person_box=None
):

    global face_worker_frame


    with face_worker_lock:

        if face_worker_busy:

            return False


        frame_to_submit = frame


        # ====================================================
        # CROP PERSON
        # ====================================================

        if person_box is not None:

            x1, y1, x2, y2 = person_box


            frame_h, frame_w = (
                frame.shape[:2]
            )


            box_w = max(
                1,
                x2 - x1
            )


            box_h = max(
                1,
                y2 - y1
            )


            pad_x = int(
                box_w * 0.15
            )


            pad_y_top = int(
                box_h * 0.12
            )


            pad_y_bottom = int(
                box_h * 0.05
            )


            crop_x1 = max(
                0,
                x1 - pad_x
            )


            crop_y1 = max(
                0,
                y1 - pad_y_top
            )


            crop_x2 = min(
                frame_w,
                x2 + pad_x
            )


            crop_y2 = min(
                frame_h,
                y2 + pad_y_bottom
            )


            person_crop = frame[
                crop_y1:crop_y2,
                crop_x1:crop_x2
            ]


            if (
                person_crop is not None
                and
                person_crop.size > 0
            ):

                frame_to_submit = (
                    person_crop
                )


        face_worker_frame = (
            frame_to_submit.copy()
        )


        face_worker_event.set()


    return True


# ============================================================
# GET NEW FACE RESULT
# ============================================================

def get_new_face_result():

    global face_worker_consumed_id


    with face_worker_lock:

        if (
            face_worker_result_id
            ==
            face_worker_consumed_id
        ):

            return False, None


        face_worker_consumed_id = (
            face_worker_result_id
        )


        return (
            True,
            face_worker_result
        )


# ============================================================
# START FACE THREAD
# ============================================================

face_thread = threading.Thread(
    target=face_recognition_worker,
    daemon=True
)


face_thread.start()


# ============================================================
# MAIN CAMERA LOOP
# ============================================================

try:

    while True:

        # ====================================================
        # READ CAMERA
        # ====================================================

        success, frame = camera.read()


        # ====================================================
        # CAMERA FAILURE
        # ====================================================

        if not success or frame is None:

            camera_failures += 1


            print(
                "Camera frame error:",
                camera_failures,
                "/",
                MAX_CAMERA_FAILURES
            )


            time.sleep(0.2)


            if (
                camera_failures
                >=
                MAX_CAMERA_FAILURES
            ):

                print()
                print("==============================")
                print(
                    "Trying to reconnect camera..."
                )
                print("==============================")


                camera.release()


                time.sleep(1)


                camera = open_camera()


                if camera is None:

                    print(
                        "Camera reconnect failed."
                    )

                    break


                print(
                    "Camera reconnected successfully."
                )


                camera_failures = 0


            continue


        camera_failures = 0


        frame_number += 1


        frame_height = frame.shape[0]

        frame_width = frame.shape[1]


        # ====================================================
        # YOLO
        # ====================================================

        try:

            results = model(
                frame,
                verbose=False,
                conf=MIN_CONFIDENCE
            )


        except Exception as error:

            print(
                "YOLO detection error:",
                error
            )


            continue


        detected_objects = []

        person_detected = False

        person_confidence = 0.0

        best_person_box = None


        # ====================================================
        # READ YOLO RESULTS
        # ====================================================

        for result in results:

            for box in result.boxes:

                confidence = float(
                    box.conf[0]
                )


                class_id = int(
                    box.cls[0]
                )


                object_name = model.names[
                    class_id
                ]


                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )


                position = get_object_position(
                    x1,
                    x2,
                    frame_width
                )


                detected_objects.append({

                    "name":
                        object_name,

                    "confidence":
                        confidence,

                    "position":
                        position,

                    "box":
                        (
                            x1,
                            y1,
                            x2,
                            y2
                        )
                })


                # =================================================
                # PERSON
                # =================================================

                if object_name == "person":

                    person_detected = True


                    if (
                        confidence
                        >
                        person_confidence
                    ):

                        person_confidence = (
                            confidence
                        )


                        best_person_box = (
                            x1,
                            y1,
                            x2,
                            y2
                        )


        # ====================================================
        # PERSON DETECTED
        #
        # PERSON HAS PRIORITY OVER OBJECTS
        # ====================================================

        if person_detected:

            # =================================================
            # FACE CHECK
            # =================================================

            if (
                frame_number
                %
                FACE_CHECK_INTERVAL
                ==
                0
            ):

                submitted = request_face_check(
                    frame,
                    best_person_box
                )


                if submitted:

                    print(
                        "Face frame sent to "
                        "background worker."
                    )


                else:

                    print(
                        "Face worker busy - "
                        "skipping frame."
                    )


            # =================================================
            # GET FACE RESULT
            # =================================================

            has_new_face_result, new_face_result = (
                get_new_face_result()
            )


            if has_new_face_result:

                latest_face_result = (
                    new_face_result
                )


            # =================================================
            # FACE RESULT AVAILABLE
            # =================================================

            if latest_face_result:

                # =============================================
                # KNOWN PERSON
                # =============================================

                if latest_face_result["known"]:

                    name = latest_face_result[
                        "name"
                    ]


                    relation = latest_face_result.get(
                        "relation"
                    )


                    confidence = latest_face_result.get(
                        "confidence",
                        0
                    )


                    print()
                    print(
                        "KNOWN PERSON:",
                        name
                    )


                    print(
                        "Relation:",
                        relation
                    )


                    print(
                        "Face confidence:",
                        round(
                            float(confidence),
                            2
                        )
                    )


                    # =========================================
                    # FACE CONFIRMATION
                    # =========================================

                    if (
                        name
                        ==
                        pending_person_name
                    ):

                        pending_person_count += 1


                    else:

                        pending_person_name = name

                        pending_person_count = 1


                    print(
                        "Face confirmations:",
                        pending_person_count,
                        "/",
                        REQUIRED_FACE_CONFIRMATIONS
                    )


                    # =========================================
                    # ANNOUNCE KNOWN PERSON
                    # =========================================

                    if (
                        pending_person_count
                        >=
                        REQUIRED_FACE_CONFIRMATIONS
                        and
                        name
                        !=
                        last_person_name
                    ):

                        # =====================================
                        # CREATE MESSAGE
                        # =====================================

                        if (
                            relation
                            and
                            relation.lower()
                            ==
                            "owner"
                        ):

                            message = (
                                f"{name} is "
                                "in front of you"
                            )


                        elif relation:

                            message = (
                                f"{name}, your "
                                f"{relation}, "
                                "is in front of you"
                            )


                        else:

                            message = (
                                f"{name} is "
                                "in front of you"
                            )


                        # =====================================
                        # SEND
                        # =====================================

                        sent = send_to_backend(
                            detection_type=
                                "face_recognition",

                            message=
                                message,

                            confidence=
                                confidence,

                            person_name=
                                name,

                            relation=
                                relation
                        )


                        if sent:

                            last_person_name = (
                                name
                            )


                    elif (
                        name
                        ==
                        last_person_name
                    ):

                        print(
                            name,
                            "already announced."
                        )


                # =============================================
                # UNKNOWN PERSON
                # =============================================

                else:

                    print(
                        "UNKNOWN PERSON"
                    )


                    pending_person_name = None

                    pending_person_count = 0


                    if (
                        last_person_name
                        !=
                        "Unknown"
                    ):

                        confidence = (
                            latest_face_result.get(
                                "confidence",
                                person_confidence
                            )
                        )


                        sent = send_to_backend(
                            detection_type=
                                "face_recognition",

                            message=
                                "Unknown person "
                                "detected in front "
                                "of you",

                            confidence=
                                confidence,

                            person_name=
                                "Unknown"
                        )


                        if sent:

                            last_person_name = (
                                "Unknown"
                            )


            # =================================================
            # IMPORTANT:
            #
            # DO NOT PROCESS OBJECTS HERE.
            #
            # Person always has priority.
            # =================================================


        # ====================================================
        # NO PERSON
        # ====================================================

        else:

            last_person_name = None

            latest_face_result = None

            pending_person_name = None

            pending_person_count = 0


            # =================================================
            # REMOVE PERSON
            # =================================================

            non_person_objects = [
                obj
                for obj in detected_objects
                if obj["name"] != "person"
            ]


            # =================================================
            # IMPORTANT OBJECT FILTER
            # =================================================

            if USE_IMPORTANT_OBJECT_FILTER:

                non_person_objects = [
                    obj
                    for obj in non_person_objects
                    if obj["name"]
                    in IMPORTANT_OBJECTS
                ]


            # =================================================
            # OBJECT DETECTED
            # =================================================

            if non_person_objects:

                # =============================================
                # ONLY ONE OBJECT IS SELECTED
                # Highest confidence object wins.
                # =============================================

                best_object = max(
                    non_person_objects,
                    key=lambda obj:
                    obj["confidence"]
                )


                object_name = best_object[
                    "name"
                ]


                confidence = best_object[
                    "confidence"
                ]


                position = best_object[
                    "position"
                ]


                message = create_object_message(
                    object_name,
                    position
                )


                print()
                print(
                    "BEST OBJECT:",
                    object_name
                )


                print(
                    "POSITION:",
                    position
                )


                print(
                    "CONFIDENCE:",
                    round(
                        confidence,
                        2
                    )
                )


                # =============================================
                # OBJECT KEY
                # =============================================

                object_key = (
                    f"{object_name}_{position}"
                )


                # =============================================
                # OBJECT CONFIRMATION
                # =============================================

                if (
                    object_key
                    ==
                    pending_object_key
                ):

                    pending_object_count += 1


                else:

                    pending_object_key = (
                        object_key
                    )

                    pending_object_count = 1


                print(
                    "Object confirmations:",
                    pending_object_count,
                    "/",
                    OBJECT_CONFIRMATIONS_REQUIRED
                )


                # =============================================
                # OBJECT CONFIRMED
                # =============================================

                if (
                    pending_object_count
                    >=
                    OBJECT_CONFIRMATIONS_REQUIRED
                ):

                    current_time = time.time()


                    # =========================================
                    # SAME OBJECT REPEAT PROTECTION
                    # =========================================

                    same_object_recently = (
                        object_key
                        ==
                        last_object_key
                        and
                        (
                            current_time
                            -
                            last_object_sent_time
                        )
                        <
                        OBJECT_REPEAT_DELAY
                    )


                    if same_object_recently:

                        print(
                            "Object already announced."
                        )


                    else:

                        # =====================================
                        # GLOBAL SPEECH COOLDOWN
                        # =====================================

                        time_since_last_announcement = (
                            current_time
                            -
                            last_announcement_time
                        )


                        if (
                            last_announcement_time == 0
                            or
                            time_since_last_announcement
                            >=
                            GLOBAL_ANNOUNCEMENT_DELAY
                        ):

                            sent = send_to_backend(
                                detection_type=
                                    "object_detection",

                                message=
                                    message,

                                confidence=
                                    confidence,

                                object_name=
                                    object_name,

                                position=
                                    position
                            )


                            if sent:

                                last_object_key = (
                                    object_key
                                )


                                last_object_sent_time = (
                                    time.time()
                                )


                        else:

                            print(
                                "Speech cooldown active - "
                                "object skipped."
                            )


            # =================================================
            # NO OBJECT
            # =================================================

            else:

                pending_object_key = None

                pending_object_count = 0

                last_object_key = ""


        # ====================================================
        # YOLO DISPLAY
        # ====================================================

        try:

            annotated_frame = results[
                0
            ].plot()


        except Exception:

            annotated_frame = (
                frame.copy()
            )


        # ====================================================
        # FACE DISPLAY
        # ====================================================

        if (
            person_detected
            and
            latest_face_result
        ):

            if latest_face_result[
                "known"
            ]:

                display_text = (
                    "Face: "
                    +
                    latest_face_result[
                        "name"
                    ]
                )


                relation = (
                    latest_face_result.get(
                        "relation"
                    )
                )


                if relation:

                    display_text += (
                        " | "
                        +
                        relation
                    )


            else:

                display_text = (
                    "Face: Unknown"
                )


            cv2.putText(
                annotated_frame,
                display_text,
                (
                    20,
                    40
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (
                    255,
                    255,
                    255
                ),
                2
            )


        # ====================================================
        # OBJECT DISPLAY
        # ====================================================

        y_position = 80


        for obj in detected_objects:

            if obj["name"] == "person":

                continue


            text = (
                f'{obj["name"]} | '
                f'{obj["position"]} | '
                f'{obj["confidence"]:.2f}'
            )


            cv2.putText(
                annotated_frame,
                text,
                (
                    20,
                    y_position
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (
                    255,
                    255,
                    255
                ),
                2
            )


            y_position += 30


            if y_position > (
                frame_height - 20
            ):

                break


        # ====================================================
        # DISPLAY
        # ====================================================

        cv2.imshow(
            "Smart Glasses AI",
            annotated_frame
        )


        # ====================================================
        # EXIT
        # ====================================================

        key = (
            cv2.waitKey(1)
            &
            0xFF
        )


        if key == ord("q"):

            print(
                "Q pressed. Closing AI Model..."
            )


            break


# ============================================================
# CLEANUP
# ============================================================

finally:

    print()
    print(
        "Stopping AI Model..."
    )


    face_worker_stop.set()

    face_worker_event.set()


    if camera is not None:

        camera.release()


    cv2.destroyAllWindows()


    print()
    print("==============================")
    print("AI Model stopped.")
    print("==============================")