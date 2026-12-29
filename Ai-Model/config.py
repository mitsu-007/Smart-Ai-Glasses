# Smart Blind Glasses - shared settings
# ============================================================
# ALL network addresses live here, in this ONE file.
# No other file in the project has a hardcoded IP address.
#
# - The ESP32-CAM is found by its mDNS name (esp32cam.local),
#   so it works on any Wi-Fi with no editing.
# - The backend and the speak service run on this same machine,
#   so localhost (127.0.0.1) never changes either.
#
# If mDNS does not work on a network, set CAMERA_URL below to
# the camera's IP address instead, for example:
#     CAMERA_URL = "http://<camera-ip-address>/capture"
# That is the ONLY line you ever need to change.
# ============================================================

# Which camera to use:
#   "webcam" = laptop/PC camera (default, works on Windows)
#   "phone"  = phone IP-camera app stream, set PHONE_CAMERA_URL below
#   "esp32"  = ESP32-CAM still-photo loop
CAMERA_SOURCE = "webcam"
WEBCAM_INDEX = 0
PHONE_CAMERA_URL = "http://192.168.1.50:8080/video"

# ESP32-CAM still-image endpoint (mDNS name - works on any Wi-Fi)
CAMERA_URL = "http://esp32cam.local/capture"

# mDNS name the ESP32-CAM announces on the network
CAMERA_MDNS_NAME = "esp32cam"

# Endpoints on the camera (used to find it and fetch photos)
CAMERA_STATUS_PATH = "/status"
CAMERA_CAPTURE_PATH = "/capture"

# Backend that receives the AI results (same machine - localhost)
BACKEND_URL = "http://127.0.0.1:8000/ai-result"

# Timeouts, in seconds
CAMERA_CONNECT_TIMEOUT = 3
CAMERA_READ_TIMEOUT = 5
MAX_CAMERA_FAILURES = 5
