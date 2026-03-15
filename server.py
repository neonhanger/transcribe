import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, JSONResponse
from faster_whisper import WhisperModel

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")
API_KEY = os.environ.get("API_KEY", "")

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    print(f"Loading model {WHISPER_MODEL} on {WHISPER_DEVICE} ({WHISPER_COMPUTE_TYPE})...")
    model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)
    print("Model loaded.")
    yield


app = FastAPI(lifespan=lifespan)


def check_api_key(request: Request):
    if not API_KEY:
        return
    key = request.headers.get("X-API-Key", "")
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def transcribe_file(path: str):
    segments_raw, info = model.transcribe(path, beam_size=5)
    segments = []
    full_text_parts = []
    for seg in segments_raw:
        segments.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
        })
        full_text_parts.append(seg.text.strip())
    return {
        "text": " ".join(full_text_parts),
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration": round(info.duration, 3),
        "segments": segments,
    }


def format_srt(segments: list[dict]) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        start = _srt_ts(seg["start"])
        end = _srt_ts(seg["end"])
        lines.append(f"{i}")
        lines.append(f"{start} --> {end}")
        lines.append(seg["text"])
        lines.append("")
    return "\n".join(lines)


def _srt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


async def save_upload(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename or "audio.wav")[1]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        data = await file.read()
        tmp.write(data)
        tmp.close()
        return tmp.name
    except Exception:
        tmp.close()
        os.unlink(tmp.name)
        raise


@app.get("/health")
def health():
    return {"status": "ok", "model": WHISPER_MODEL, "device": WHISPER_DEVICE}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), _=Depends(check_api_key)):
    path = await save_upload(file)
    try:
        result = transcribe_file(path)
        return JSONResponse(result)
    finally:
        os.unlink(path)


@app.post("/transcribe/srt")
async def transcribe_srt(file: UploadFile = File(...), _=Depends(check_api_key)):
    path = await save_upload(file)
    try:
        result = transcribe_file(path)
        srt = format_srt(result["segments"])
        return PlainTextResponse(srt, media_type="text/plain")
    finally:
        os.unlink(path)


@app.get("/", response_class=HTMLResponse)
def index():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
