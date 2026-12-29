from flask import Flask, request, jsonify
import subprocess
import sys
import threading

app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "Speak Model is running",
        "platform": sys.platform
    })


@app.route("/speak", methods=["POST"])
def speak():
    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data received"
            }), 400

        # Accept "message" from the backend
        message = data.get("message", "")

        if not message:
            return jsonify({
                "success": False,
                "error": "No message provided"
            }), 400

        message = str(message).strip()

        if not message:
            return jsonify({
                "success": False,
                "error": "Message is empty"
            }), 400

        print(f"[TTS] Speaking: {message}")

        # Text-to-speech: macOS "say", Windows built-in SAPI voice
        if sys.platform == "darwin":
            subprocess.Popen(
                ["say", message],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        elif sys.platform.startswith("win"):
            def _speak_windows(text):
                import win32com.client
                win32com.client.Dispatch("SAPI.SpVoice").Speak(text)
            threading.Thread(target=_speak_windows, args=(message,), daemon=True).start()
        else:
            subprocess.Popen(
                ["espeak", message],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

        return jsonify({
            "success": True,
            "message": message
        })

    except Exception as e:
        print(f"[TTS ERROR] {e}")

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    print("=" * 50)
    print("       SMART GLASSES - SPEAK MODEL")
    print(f"              {sys.platform} Version")
    print("=" * 50)
    print("[TTS] Using built-in text-to-speech for this OS")
    print("[SERVER] Starting on port 5001...")
    print("=" * 50)

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False,
        threaded=True
    )