import os
import sys
from pathlib import Path

import numpy as np
from deepface import DeepFace

from database import (
    create_database,
    add_person,
    get_all_people
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

# Always resolve paths relative to the AI-Model directory.
BASE_DIR = Path(__file__).resolve().parent


# ============================================================
# SETTINGS
# ============================================================

MODEL_NAME = "Facenet512"

# RetinaFace gives better face detection but is slower.
# Keep this for recognition accuracy.
LIVE_DETECTOR_BACKEND = "retinaface"

# Registration happens only occasionally, so accuracy is
# more important than speed here.
REGISTRATION_DETECTOR_BACKEND = "retinaface"

# Smaller value = stricter recognition.
MATCH_THRESHOLD = 0.38

MIN_IMAGES = 6

TOP_MATCHES_PER_PERSON = 3
MIN_SUPPORTING_MATCHES = 2

# Minimum difference between first and second identity.
AMBIGUITY_MARGIN = 0.04

# Ignore extremely small faces.
MIN_LIVE_FACE_SIZE = 45

# Ignore weak detections.
MIN_FACE_DETECTION_CONFIDENCE = 0.60

SUPPORTED_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
)


# ============================================================
# COSINE DISTANCE
# ============================================================

def cosine_distance(a, b):

    a = np.asarray(
        a,
        dtype=np.float32
    )

    b = np.asarray(
        b,
        dtype=np.float32
    )

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 999.0

    similarity = (
        np.dot(a, b)
        /
        (
            norm_a *
            norm_b
        )
    )

    return float(
        1 - similarity
    )


# ============================================================
# FIND IMAGES
# ============================================================

def get_image_files(folder_path):

    folder_path = Path(folder_path)

    images = []

    if not folder_path.is_dir():
        return images

    for file_path in folder_path.iterdir():

        if (
            file_path.is_file()
            and
            file_path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        ):
            images.append(
                str(file_path.resolve())
            )

    images.sort()

    return images


# ============================================================
# CREATE EMBEDDING
# ============================================================

def create_embedding(
    image,
    enforce_detection=True,
    detector_backend=LIVE_DETECTOR_BACKEND
):

    try:

        results = DeepFace.represent(
            img_path=image,
            model_name=MODEL_NAME,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            align=True
        )

        return results

    except Exception as error:

        print(
            "Face processing error:",
            error
        )

        return []


# ============================================================
# REGISTER PERSON
# ============================================================

def register_person(
    name,
    relation,
    image_folder
):

    create_database()

    print()
    print("==============================")
    print(" FACE REGISTRATION")
    print("==============================")

    print(
        "Name:",
        name
    )

    print(
        "Relation:",
        relation
    )

    print(
        "Folder:",
        image_folder
    )

    image_folder = Path(
        image_folder
    ).resolve()

    if not image_folder.is_dir():

        print()
        print(
            "ERROR: Folder does not exist."
        )

        print(
            image_folder
        )

        return False

    image_files = get_image_files(
        image_folder
    )

    print()
    print(
        "Photos found:",
        len(image_files)
    )

    if len(image_files) == 0:

        print(
            "No photos found."
        )

        return False

    if len(image_files) < MIN_IMAGES:

        print(
            "WARNING: Recommended minimum:",
            MIN_IMAGES
        )

    successful = 0
    failed = 0

    # ========================================================
    # PROCESS EVERY PHOTO
    # ========================================================

    for index, image_path in enumerate(
        image_files,
        start=1
    ):

        print()
        print(
            f"[{index}/{len(image_files)}]",
            os.path.basename(
                image_path
            )
        )

        # First attempt: RetinaFace
        results = create_embedding(
            image_path,
            enforce_detection=True,
            detector_backend=REGISTRATION_DETECTOR_BACKEND
        )

        # Fallback: OpenCV
        if not results:

            print(
                "RetinaFace did not detect a face."
            )

            print(
                "Trying OpenCV fallback..."
            )

            results = create_embedding(
                image_path,
                enforce_detection=True,
                detector_backend="opencv"
            )

        if not results:

            print(
                "FAILED - Face not detected."
            )

            failed += 1

            continue

        if len(results) > 1:

            print(
                "FAILED - Multiple faces detected."
            )

            failed += 1

            continue

        try:

            embedding = results[0][
                "embedding"
            ]

            add_person(
                name,
                relation,
                image_path,
                embedding
            )

            successful += 1

            print(
                "SUCCESS"
            )

        except Exception as error:

            failed += 1

            print(
                "FAILED:",
                error
            )

    print()
    print("==============================")
    print(" REGISTRATION FINISHED")
    print("==============================")

    print(
        "Successful:",
        successful
    )

    print(
        "Failed:",
        failed
    )

    return successful > 0


# ============================================================
# FACE RECOGNIZER
# ============================================================

class FaceRecognizer:

    def __init__(self):

        create_database()

        self.people = []

        self.reload_database()


    # ========================================================
    # LOAD DATABASE
    # ========================================================

    def reload_database(self):

        self.people = get_all_people()

        print()
        print("==============================")
        print(" FACE DATABASE")
        print("==============================")

        print(
            "Total embeddings:",
            len(self.people)
        )

        counts = {}

        for person in self.people:

            name = person.get(
                "name",
                "Unknown"
            )

            counts[name] = (
                counts.get(
                    name,
                    0
                )
                + 1
            )

        for name, count in counts.items():

            print(
                name,
                "->",
                count,
                "photos"
            )

        print("==============================")
        print()


    # ========================================================
    # RECOGNIZE FACE
    # ========================================================

    def recognize(
        self,
        frame
    ):

        faces = []

        if not self.people:

            print(
                "Face database is empty."
            )

            return faces

        # ====================================================
        # DETECT LIVE FACE
        # ====================================================

        results = create_embedding(
            frame,
            enforce_detection=True,
            detector_backend=LIVE_DETECTOR_BACKEND
        )

        if not results:

            print(
                "NO LIVE FACE DETECTED"
            )

            return faces

        # ====================================================
        # PROCESS EACH DETECTED FACE
        # ====================================================

        for detected_face in results:

            if "embedding" not in detected_face:
                continue

            area = detected_face.get(
                "facial_area",
                {}
            ) or {}

            face_w = int(
                area.get(
                    "w",
                    0
                ) or 0
            )

            face_h = int(
                area.get(
                    "h",
                    0
                ) or 0
            )

            detection_confidence = float(
                detected_face.get(
                    "face_confidence",
                    1.0
                ) or 0.0
            )

            print(
                "Live face:",
                face_w,
                "x",
                face_h,
                "| detection confidence:",
                round(
                    detection_confidence,
                    3
                )
            )

            # =================================================
            # FACE SIZE CHECK
            # =================================================

            if (
                face_w > 0
                and
                face_h > 0
                and
                min(
                    face_w,
                    face_h
                ) < MIN_LIVE_FACE_SIZE
            ):

                print(
                    "LIVE FACE TOO SMALL"
                )

                continue

            # =================================================
            # DETECTION CONFIDENCE CHECK
            # =================================================

            if (
                detection_confidence
                <
                MIN_FACE_DETECTION_CONFIDENCE
            ):

                print(
                    "LIVE FACE DETECTION TOO WEAK"
                )

                continue

            live_embedding = detected_face[
                "embedding"
            ]

            # =================================================
            # GROUP DATABASE BY PERSON
            # =================================================

            grouped = {}

            for person in self.people:

                name = person.get(
                    "name",
                    "Unknown"
                )

                grouped.setdefault(
                    name,
                    []
                ).append(
                    person
                )

            candidates = []

            # =================================================
            # COMPARE AGAINST EACH PERSON
            # =================================================

            for name, samples in grouped.items():

                distances = []

                for person in samples:

                    try:

                        distance = cosine_distance(
                            live_embedding,
                            person["embedding"]
                        )

                        distances.append(
                            (
                                distance,
                                person
                            )
                        )

                    except Exception as error:

                        print(
                            "Comparison error:",
                            error
                        )

                if not distances:
                    continue

                distances.sort(
                    key=lambda item:
                    item[0]
                )

                # Best two reference photos
                best_two = distances[
                    :min(
                        2,
                        len(distances)
                    )
                ]

                score = (
                    sum(
                        item[0]
                        for item in best_two
                    )
                    /
                    len(best_two)
                )

                candidates.append({

                    "name":
                        name,

                    "score":
                        float(score),

                    "best_single":
                        float(
                            distances[0][0]
                        ),

                    "person":
                        distances[0][1]
                })

            if not candidates:

                faces.append({

                    "known":
                        False,

                    "name":
                        "Unknown",

                    "relation":
                        "",

                    "confidence":
                        0.0,

                    "distance":
                        999.0
                })

                continue

            # =================================================
            # SORT BEST MATCH FIRST
            # =================================================

            candidates.sort(
                key=lambda item:
                item["score"]
            )

            print()
            print(
                "FACE MATCH SCORES:"
            )

            for candidate in candidates[
                :TOP_MATCHES_PER_PERSON
            ]:

                print(
                    candidate["name"],
                    "| avg best-2:",
                    round(
                        candidate["score"],
                        3
                    ),
                    "| best single:",
                    round(
                        candidate["best_single"],
                        3
                    )
                )

            best = candidates[0]

            second = (
                candidates[1]
                if len(candidates) > 1
                else None
            )

            best_score = best[
                "score"
            ]

            gap = 999.0

            if second is not None:

                gap = (
                    second["score"]
                    -
                    best_score
                )

                print(
                    "Best-vs-second gap:",
                    round(
                        gap,
                        3
                    )
                )

            # =================================================
            # DETERMINE KNOWN / UNKNOWN
            # =================================================

            is_known = (
                best_score
                <= MATCH_THRESHOLD
                and
                (
                    second is None
                    or
                    gap >= AMBIGUITY_MARGIN
                )
            )

            if is_known:

                best_person = best[
                    "person"
                ]

                confidence = max(
                    0.0,
                    min(
                        1.0,
                        1.0
                        -
                        (
                            best_score
                            /
                            MATCH_THRESHOLD
                        )
                    )
                )

                print(
                    "MATCH:",
                    best_person["name"],
                    "| score:",
                    round(
                        best_score,
                        3
                    )
                )

                faces.append({

                    "known":
                        True,

                    "name":
                        best_person["name"],

                    "relation":
                        best_person.get(
                            "relation",
                            ""
                        ),

                    "confidence":
                        confidence,

                    "distance":
                        best_score
                })

            else:

                if best_score > MATCH_THRESHOLD:

                    print(
                        "UNKNOWN - best score",
                        round(
                            best_score,
                            3
                        ),
                        "is above threshold",
                        MATCH_THRESHOLD
                    )

                else:

                    print(
                        "UNKNOWN - identity ambiguous."
                    )

                faces.append({

                    "known":
                        False,

                    "name":
                        "Unknown",

                    "relation":
                        "",

                    "confidence":
                        0.0,

                    "distance":
                        best_score
                })

        return faces


# ============================================================
# TERMINAL REGISTRATION
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 4:

        print()
        print(
            "Usage:"
        )

        print()

        print(
            'python face_recognition_module.py '
            '"Name" "Relation" '
            '"faces/PersonFolder"'
        )

        print()

        print(
            "Example:"
        )

        print()

        print(
            'python face_recognition_module.py '
            '"Himanshu" "Owner" '
            '"faces/Himanshu"'
        )

        print()

    else:

        register_person(
            sys.argv[1],
            sys.argv[2],
            sys.argv[3]
        )