"""Spoken-language detection API.

POST /api/detect  (multipart, field "audio")  ->  {"language", "confidence", "candidates": [...]}
Runs Whisper locally via faster-whisper; no external API calls, audio is deleted after use.
"""
import os
import tempfile

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")   # tiny | base | small | medium | large-v3
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
SAMPLE_RATE = 16_000
ANALYZE_SECONDS = 30                               # Whisper detects from the first 30 s
MIN_SECONDS = 1.0

app = FastAPI(title="Spoken language detector")
model = WhisperModel(MODEL_SIZE, device="auto", compute_type="int8")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_SIZE}


@app.post("/api/detect")
def detect(audio: UploadFile = File(...)):
    data = audio.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not data:
        raise HTTPException(400, "No audio received.")

    suffix = os.path.splitext(audio.filename or "")[1] or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            samples: np.ndarray = decode_audio(tmp.name, sampling_rate=SAMPLE_RATE)
        except Exception:
            raise HTTPException(415, "Could not read this audio format.")

    if len(samples) < MIN_SECONDS * SAMPLE_RATE:
        raise HTTPException(422, "Audio is too short. Record at least a few seconds of speech.")

    samples = samples[: ANALYZE_SECONDS * SAMPLE_RATE]
    language, probability, all_probs = model.detect_language(audio=samples)
    top = sorted(all_probs, key=lambda p: p[1], reverse=True)[:5]

    return {
        "language": language,
        "confidence": round(float(probability), 4),
        "candidates": [{"language": l, "confidence": round(float(p), 4)} for l, p in top],
        "seconds_analyzed": round(len(samples) / SAMPLE_RATE, 1),
    }


# Serve the frontend from the same origin (no CORS needed).
app.mount("/", StaticFiles(directory="static", html=True), name="static")
