# Voice Detect (Starter)

A tiny Python app that:
1) records your voice from the mic,
2) turns speech into text,
3) fixes grammar,
4) estimates a simple "confidence" score from pauses, pace, fillers, and silence.

## 0) Install Python
Install Python 3.9+ from python.org, then open this folder in VS Code.

## 1) Create a virtual environment (one time)
On Windows PowerShell:
```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS/Linux:
```
python3 -m venv .venv
source .venv/bin/activate
```

## 2) Install dependencies
```
pip install -r requirements.txt
```

> Optional but recommended: Install Java 8+ if you want offline grammar checking with LanguageTool. Without Java, the code will try the public API (internet required).

## 3) Run
```
python app.py
```

Follow the on-screen prompts. Your recordings and results will be saved in `runs/`.
