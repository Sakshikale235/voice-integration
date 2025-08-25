#!/usr/bin/env python3
import os, sys, time, threading, queue, zipfile, shutil, math, json, re
from pathlib import Path

import numpy as np

# Audio
import sounddevice as sd
import soundfile as sf

# STT
from vosk import Model, KaldiRecognizer

# VAD
import webrtcvad

# Grammar
try:
    import language_tool_python
except Exception as e:
    language_tool_python = None

import requests

SAMPLE_RATE = 16000
CHANNELS = 1
MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
MODEL_DIR = Path("models") / "vosk-model-small-en-us-0.15"
RUNS_DIR = Path("runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)

FILLERS = [
    "um", "uh", "erm", "hmm", "like", "you know", "kinda", "kind of",
    "sort of", "actually", "basically", "literally", "i mean"
]

def download_vosk_model():
    if MODEL_DIR.exists():
        return
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    zip_path = MODEL_DIR.parent / "vosk-model-small-en-us-0.15.zip"
    print("Downloading Vosk small model (~50MB). This is a one-time step...")
    with requests.get(MODEL_URL, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    done = int(50 * downloaded / (total or 1))
                    print("\r[{}{}] {:,.0f}%".format("#"*done, "."*(50-done), 100*(downloaded/(total or downloaded))), end="")
    print("\nUnzipping...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(MODEL_DIR.parent)
    # Model folder might be named exactly as expected; otherwise find it
    if not MODEL_DIR.exists():
        # find the first directory that starts with 'vosk-model-small-en-us'
        for p in MODEL_DIR.parent.iterdir():
            if p.is_dir() and p.name.startswith("vosk-model-small-en-us"):
                p.rename(MODEL_DIR)
                break
    zip_path.unlink(missing_ok=True)
    print("Model ready.")

def record_until_enter(max_seconds=120):
    """
    Record mono audio at 16 kHz until the user presses Enter or max_seconds reached.
    Returns numpy float32 waveform and duration seconds.
    """
    print("\n🎙️  Recording... Speak now. Press ENTER to stop.")
    stop_flag = threading.Event()
    frames = []

    def wait_for_enter():
        try:
            input()
        except EOFError:
            pass
        stop_flag.set()

    t = threading.Thread(target=wait_for_enter, daemon=True)
    t.start()

    def callback(indata, frames_count, time_info, status):
        if status:
            print(status, file=sys.stderr)
        frames.append(indata.copy())
        if stop_flag.is_set():
            raise sd.CallbackStop

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32", callback=callback):
        start = time.time()
        try:
            while not stop_flag.is_set() and time.time() - start < max_seconds:
                sd.sleep(50)
        except sd.CallbackStop:
            pass
    audio = np.concatenate(frames, axis=0) if frames else np.zeros((0, CHANNELS), dtype=np.float32)
    duration = audio.shape[0] / SAMPLE_RATE if audio.size else 0.0
    print(f"⏹️  Stopped. Duration: {duration:.1f}s")
    return audio.flatten(), duration

def save_wav(audio, path):
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")

def transcribe_vosk(wav_path):
    if not MODEL_DIR.exists():
        download_vosk_model()
    model = Model(str(MODEL_DIR))
    rec = KaldiRecognizer(model, SAMPLE_RATE)
    rec.SetWords(True)
    text_parts = []
    with sf.SoundFile(wav_path) as f:
        while True:
            data = f.read(frames=4000, dtype='int16')
            if len(data) == 0:
                break
            ok = rec.AcceptWaveform(data.tobytes())
            if ok:
                res = json.loads(rec.Result())
                if 'text' in res:
                    text_parts.append(res['text'])
        final = json.loads(rec.FinalResult())
        if 'text' in final:
            text_parts.append(final['text'])
    transcript = " ".join([p.strip() for p in text_parts if p.strip()])
    return transcript.strip()

def analyze_audio_confidence(audio, transcript, duration_s):
    """
    Compute simple features:
    - words per minute
    - filler rate
    - silence ratio (via WebRTC VAD)
    - number of pauses (>0.5s)
    - volume stability (RMS std)
    """
    if duration_s <= 0:
        return {
            "words_per_minute": 0,
            "fillers_per_100w": 0,
            "silence_ratio": 1.0,
            "num_pauses": 0,
            "confidence_score": 0.0
        }

    words = re.findall(r"[a-zA-Z']+", transcript.lower())
    num_words = len(words)
    wpm = num_words / (duration_s / 60.0) if duration_s > 0 else 0.0

    # filler count
    filler_count = sum(words.count(f) for f in FILLERS)
    fillers_per_100w = (filler_count / max(num_words,1)) * 100.0

    # VAD-based silence / pauses
    vad = webrtcvad.Vad(2)  # 0-3 (aggressiveness). 2 is moderate.
    frame_ms = 30
    frame_len = int(SAMPLE_RATE * (frame_ms/1000.0))
    # Convert to 16-bit PCM bytes
    ints = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
    total_frames = len(ints) // frame_len
    voiced_flags = []
    for i in range(total_frames):
        frame = ints[i*frame_len:(i+1)*frame_len].tobytes()
        is_voiced = vad.is_speech(frame, SAMPLE_RATE)
        voiced_flags.append(is_voiced)

    # Compute silence ratio and pauses
    voiced_flags = np.array(voiced_flags, dtype=bool)
    silence_ratio = 1.0 - (voiced_flags.sum() / max(len(voiced_flags),1))
    # Count pauses: sequences of >= 0.5s unvoiced
    min_pause_frames = int(0.5 / (frame_ms/1000.0))
    num_pauses = 0
    count = 0
    for flag in voiced_flags:
        if not flag:
            count += 1
        else:
            if count >= min_pause_frames:
                num_pauses += 1
            count = 0
    if count >= min_pause_frames:
        num_pauses += 1

    # Volume stability: std of RMS across 1s windows
    win = SAMPLE_RATE
    if len(ints) >= win:
        rms = []
        for i in range(0, len(ints), win):
            chunk = ints[i:i+win]
            if len(chunk) == 0: break
            rms.append(float(np.sqrt(np.mean((chunk.astype(np.float32)/32768.0)**2))))
        rms = np.array(rms) if rms else np.array([0.0])
        rms_std = float(np.std(rms))
    else:
        rms_std = 0.0

    # Map features to a 0-100 confidence
    # Normalize/clip ranges
    def clamp01(x): return max(0.0, min(1.0, x))

    # WPM target ~ 120-160
    wpm_norm = clamp01((wpm - 60) / (160 - 60))  # 0 at 60, 1 at 160+
    # fillers: 0% best, 10%+ worst
    filler_norm = 1.0 - clamp01(fillers_per_100w / 10.0)
    # silence ratio: 0 best (all voiced), 0.6+ worst
    silence_norm = 1.0 - clamp01(silence_ratio / 0.6)
    # pauses: 0-6+ per minute
    ppm = num_pauses / max(duration_s/60.0, 1e-6)
    pauses_norm = 1.0 - clamp01(ppm / 6.0)
    # volume stability: std 0.0-0.05 best, >0.2 worst
    vol_norm = 1.0 - clamp01((rms_std - 0.05) / (0.2 - 0.05))

    confidence = (
        0.35 * wpm_norm +
        0.20 * pauses_norm +
        0.20 * silence_norm +
        0.15 * filler_norm +
        0.10 * vol_norm
    ) * 100.0

    return {
        "words_per_minute": float(wpm),
        "fillers_per_100w": float(fillers_per_100w),
        "silence_ratio": float(silence_ratio),
        "num_pauses": int(num_pauses),
        "volume_rms_std": float(rms_std),
        "confidence_score": float(round(confidence, 1))
    }

def grammar_fix(text):
    # Simple capital/punctuation fallback
    def naive_fix(t):
        t = t.strip()
        if not t:
            return t, []
        t = t[0:1].upper() + t[1:]
        if not re.search(r"[.!?]$", t):
            t += "."
        return t, []

    if not text:
        return "", []

    if language_tool_python is None:
        print("language_tool_python not installed properly; using naive grammar fix.")
        return naive_fix(text)

    try:
        # Try using the public API (no Java required, needs internet)
        tool = language_tool_python.LanguageToolPublicAPI('en-US')
        matches = tool.check(text)
        corrected = language_tool_python.utils.correct(text, matches)
        # Convert matches to a simple list for printing
        tips = []
        for m in matches[:20]:
            tips.append({
                "message": m.message,
                "replacements": m.replacements[:3],
                "offset": m.offset,
                "errorLength": m.errorLength
            })
        return corrected, tips
    except Exception as e:
        # Fallback to local server if Java is available
        try:
            tool = language_tool_python.LanguageTool('en-US')
            matches = tool.check(text)
            corrected = language_tool_python.utils.correct(text, matches)
            tips = []
            for m in matches[:20]:
                tips.append({
                    "message": m.message,
                    "replacements": m.replacements[:3],
                    "offset": m.offset,
                    "errorLength": m.errorLength
                })
            return corrected, tips
        except Exception as e2:
            print("Grammar tool failed; using naive fallback.", e2)
            return naive_fix(text)

def main():
    print("==== Voice Detect ====")
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1) Record
    audio, dur = record_until_enter(max_seconds=180)
    if dur < 0.5:
        print("I didn't catch anything. Try again and speak closer to the mic.")
        return
    wav_path = run_dir / "recording.wav"
    save_wav(audio, wav_path)
    print(f"Saved audio -> {wav_path}")

    # 2) Transcribe
    print("\n⏳ Transcribing with Vosk (first run may download the model)...")
    transcript = transcribe_vosk(str(wav_path))
    print("\n📝 Transcript:")
    print(transcript or "[no words recognized]")

    # 3) Grammar
    print("\n🧹 Grammar & Spelling Fix:")
    corrected, tips = grammar_fix(transcript)
    print(corrected)
    if tips:
        print("\nSuggestions:")
        for t in tips[:10]:
            repl = (", ".join(t["replacements"])) if t.get("replacements") else "(none)"
            print(f"- {t['message']}  -> Try: {repl}")

    # 4) Confidence features
    print("\n📊 Confidence Analysis:")
    metrics = analyze_audio_confidence(audio, transcript, dur)
    for k, v in metrics.items():
        print(f"{k}: {v}")

    # Save results
    result = {
        "run_id": run_id,
        "duration_s": dur,
        "transcript": transcript,
        "corrected_text": corrected,
        "metrics": metrics
    }
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nAll files saved in: {run_dir.resolve()}")
    print("Done.")

if __name__ == "__main__":
    main()
