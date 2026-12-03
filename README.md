[README.md](https://github.com/user-attachments/files/35818967/README.md)
# Spoken language detector

Record or upload speech and get the language back, with the top five candidates and confidence scores.
Backend: FastAPI + Whisper (faster-whisper, runs locally). Frontend: one static HTML page.

## Run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn main:app --reload

Open http://localhost:8000. The first start downloads the Whisper model (~150 MB for `base`).
Microphone access needs `localhost` or HTTPS.

## Docker

    docker build -t lang-detect . && docker run -p 8000:8000 lang-detect

## Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| WHISPER_MODEL | base | `tiny` is fastest; `small`/`medium`/`large-v3` are more accurate, especially for lower-resource languages |
| MAX_UPLOAD_MB | 25 | Upload size limit |

## Going to production

- Put it behind HTTPS (required for the microphone) and add rate limiting at the proxy.
- Use a GPU and `large-v3` for best accuracy across ~99 languages.
- Accuracy drops on clips under ~3 seconds, heavy noise, or code-switching (mixed languages).
- Prefer a hosted API instead? Replace the body of `detect()` with a call to your provider; the frontend only needs the same JSON shape.
