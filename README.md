# Smart Blind Glasses

Smart glasses for blind people: a camera sees what is in front of the
person, the AI model recognises objects and known faces, and the result
is spoken out loud.

Example announcements: "chair is in front of you",
"Aditya, your friend, is in front of you".

## How it works

1. **ESP32-CAM** (GC2145) takes a photo when asked (`GET /capture`).
2. **Ai-Model** fetches photos, runs YOLO object detection and DeepFace
   face recognition, and sends the result to the backend.
3. **Smart-Glasses-Backend** (FastAPI) receives the result and forwards
   the message to the speak service.
4. **Speak-Model** (Flask, macOS `say`) speaks the message out loud.

## No IP addresses to type

There are no hardcoded network addresses anywhere in the code. All
addresses live in one place: `Ai-Model/config.py`.

- The camera is found by its network name, `http://esp32cam.local`,
  so it works on any Wi-Fi with no editing.
- If that name does not work on a network, the program scans the
  Wi-Fi for the camera by itself.
- The backend and speak service run on the same machine, so they use
  localhost (`127.0.0.1`), which never changes.

If you ever need to point at a camera directly, change one line in
`Ai-Model/config.py`: `CAMERA_URL`.

## Setup

### 1. ESP32-CAM

- Arduino IDE: install the "esp32" board package, version 3.0 or
  newer (the GC2145 sensor needs it). Board: "AI Thinker ESP32-CAM".
  Enable PSRAM.
- Open `esp32cam_gc2145_capture/esp32cam_gc2145_capture.ino`, set
  `WIFI_SSID` and `WIFI_PASSWORD` to your Wi-Fi, and upload.
- Open the Serial Monitor (115200 baud) to see the camera's IP.
- Check it works: open http://esp32cam.local in a browser - you
  should see a photo.

### 2. Install Python packages

From the `Smart-Glasses-Backend` folder:

```
pip install -r requirements.txt
```

The AI model also needs: ultralytics, opencv-python, numpy,
requests, deepface.

### 3. Run the three services (three terminals, in this order)

1. Speak service (macOS):
   ```
   python Speak-Model/app.py
   ```
   Runs on port 5001.
2. Backend, from the `Smart-Glasses-Backend` folder:
   ```
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```
   Runs on port 8000.
3. AI model:
   ```
   python Ai-Model/main.py
   ```
   Finds the ESP32-CAM by itself and starts announcing.
   Press Q to stop.

### 4. Faces

Known faces live in `Ai-Model/faces/` (one folder per person) and in
`Ai-Model/people.db`. Add a person with:

```
python face_recognition_module.py "Name" "Friend" "faces/Name.jpg"
```

## Files

- `Ai-Model/` - AI model (YOLO + face recognition) and `config.py`
- `Smart-Glasses-Backend/` - FastAPI backend
- `Speak-Model/` - text-to-speech service (macOS)
- `esp32cam_gc2145_capture/` - Arduino sketch for the ESP32-CAM
