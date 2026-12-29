from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
from typing import Optional
import requests


app = FastAPI(
    title="AI Smart Glasses Backend",
    description="Backend connecting AI detection, frontend and TTS",
    version="1.0.0"
)


# ============================================================
# CONFIGURATION
# ============================================================

# Speak-Model is running on the SAME Mac
# Speak-Model uses port 5001 because macOS Control Center
# occupies port 5000.
MEMBER4_TTS_URL = "http://127.0.0.1:5001/speak"


# ============================================================
# LATEST AI RESULT
# ============================================================

latest_result = None


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",

        "http://localhost:5173",
        "http://127.0.0.1:5173",

    ],

    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# AI RESULT DATA MODEL
# ============================================================

class AIMessage(BaseModel):
    type: str
    message: str
    confidence: Optional[float] = None
    identity: Optional[str] = None


# ============================================================
# HOME / HEALTH ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "status": "Backend is running",
        "ai_endpoint": "/ai-result",
        "frontend_endpoint": "/latest-result",
        "cors": "enabled",
        "tts_url": MEMBER4_TTS_URL,
        "latest_result_available": latest_result is not None
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "online",
        "latest_result_available": latest_result is not None,
        "timestamp": datetime.now().isoformat()
    }


# ============================================================
# MEMBER 2 -> BACKEND
# RECEIVE AI DETECTION RESULT
# ============================================================

@app.post("/ai-result")
def receive_ai_result(data: AIMessage):

    global latest_result

    print()
    print("=" * 60)
    print("           NEW AI RESULT RECEIVED")
    print("=" * 60)

    print("Type       :", data.type)
    print("Identity   :", data.identity)
    print("Confidence :", data.confidence)
    print("Message    :", data.message)

    # --------------------------------------------------------
    # CREATE RESULT
    # --------------------------------------------------------

    latest_result = {
        "type": data.type,
        "identity": data.identity,
        "confidence": data.confidence,
        "message": data.message,
        "timestamp": datetime.now().isoformat()
    }

    print()
    print("Saved latest result:")
    print(latest_result)

    # --------------------------------------------------------
    # SEND RESULT TO SPEAK MODEL
    # --------------------------------------------------------

    tts_status = "not_sent"

    try:

        print()
        print("Sending message to Speak-Model...")
        print("TTS URL:", MEMBER4_TTS_URL)

        response = requests.post(
            MEMBER4_TTS_URL,
            json={
                "message": data.message
            },
            timeout=3
        )

        print("Speak-Model HTTP status:", response.status_code)

        try:
            print("Speak-Model response:", response.json())
        except Exception:
            print("Speak-Model response:", response.text)

        if 200 <= response.status_code < 300:
            tts_status = "sent"
        else:
            tts_status = "failed"

    except requests.exceptions.RequestException as e:

        print("Speak-Model connection error:", e)

        tts_status = "failed"

    # --------------------------------------------------------
    # RESPONSE
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("AI RESULT SAVED SUCCESSFULLY")
    print("=" * 60)
    print()

    return {
        "status": "success",
        "message": "AI result received and stored",
        "tts": tts_status,
        "data": latest_result
    }


# ============================================================
# FRONTEND -> BACKEND
# GET LATEST AI RESULT
# ============================================================

@app.get("/latest-result")
def get_latest_result():

    if latest_result is None:

        return {
            "status": "waiting",
            "message": "No AI result received yet",
            "data": None
        }

    return {
        "status": "success",
        "data": latest_result,

        "type": latest_result.get("type"),
        "identity": latest_result.get("identity"),
        "confidence": latest_result.get("confidence"),
        "message": latest_result.get("message"),
        "timestamp": latest_result.get("timestamp")
    }


# ============================================================
# CLEAR CURRENT RESULT
# ============================================================

@app.delete("/latest-result")
def clear_latest_result():

    global latest_result

    latest_result = None

    print()
    print("Latest AI result cleared.")

    return {
        "status": "success",
        "message": "Latest AI result cleared"
    }


# ============================================================
# TEST ENDPOINT
# ============================================================

@app.post("/test-result")
def test_result():

    global latest_result

    latest_result = {
        "type": "person",
        "identity": "Test Person",
        "confidence": 95.0,
        "message": "Test Person detected",
        "timestamp": datetime.now().isoformat()
    }

    print()
    print("=" * 60)
    print("TEST RESULT CREATED")
    print("=" * 60)
    print(latest_result)
    print()

    return {
        "status": "success",
        "message": "Test AI result created",
        "data": latest_result
    }


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    print("=" * 60)
    print("          AI SMART GLASSES BACKEND")
    print("                  macOS")
    print("=" * 60)
    print("Backend : http://127.0.0.1:8000")
    print("TTS     : http://127.0.0.1:5001")
    print("=" * 60)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
