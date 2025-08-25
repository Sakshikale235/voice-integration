import os
import tempfile
from flask import Flask, render_template, request, jsonify
import speech_recognition as sr
import language_tool_python

app = Flask(__name__)

# Load grammar checker
tool = language_tool_python.LanguageTool("en-US")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/process_audio", methods=["POST"])
def process_audio():
    print("🎤 Received request...")

    if "audio" not in request.files:
        print("❌ No audio file received")
        return jsonify({"error": "No audio file"}), 400

    file = request.files["audio"]
    print(f"📂 Got audio file: {file.filename}")

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        file.save(tmp.name)
        audio_path = tmp.name

    # Speech recognition
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_path) as source:
        audio = recognizer.record(source)

    try:
        transcript = recognizer.recognize_google(audio)
        print(f"✅ Transcript: {transcript}")
    except sr.UnknownValueError:
        transcript = ""
        print("❌ Could not understand audio")
    except sr.RequestError as e:
        transcript = ""
        print(f"⚠️ API error: {e}")

    # Grammar correction
    corrected = transcript
    if transcript:
        matches = tool.check(transcript)
        corrected = language_tool_python.utils.correct(transcript, matches)

    # Fake confidence (since Google API doesn’t return it directly)
    confidence = round(len(transcript) / 100, 2) if transcript else 0

    # Cleanup
    os.remove(audio_path)

    return jsonify({
        "transcript": transcript,
        "corrected": corrected,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(debug=True)
