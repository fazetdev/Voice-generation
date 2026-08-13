from fastapi import FastAPI, Form
from fastapi.responses import FileResponse, JSONResponse
from pydub import AudioSegment
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
import subprocess
import uuid
import re
import json

app = FastAPI(title="Fazet AI Voice Studio")

BASE_DIR = Path("/root/piper-tts/voice-studio")
PIPER = Path("/root/piper-tts/piper/piper")
VOICE_DIR = Path("/root/piper-tts/voices")
OUTPUT_DIR = BASE_DIR / "output"
HTML = BASE_DIR / "index.html"
HISTORY_FILE = BASE_DIR / "history.json"

VOICES = {
    "ryan": VOICE_DIR / "en_US-ryan-medium.onnx",
    "lessac": VOICE_DIR / "en_US-lessac-medium.onnx",
}

PLATFORMS = {
    "youtube": OUTPUT_DIR / "youtube",
    "facebook": OUTPUT_DIR / "facebook",
    "linkedin": OUTPUT_DIR / "linkedin",
}

OUTPUT_DIR.mkdir(exist_ok=True)

for directory in PLATFORMS.values():
    directory.mkdir(parents=True, exist_ok=True)


jobs = {}
jobs_lock = Lock()


def load_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        return json.loads(HISTORY_FILE.read_text())
    except Exception:
        return []


def save_history(history):
    HISTORY_FILE.write_text(
        json.dumps(history, indent=2)
    )


def split_text(text: str, max_chars: int = 1000):
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    chunks = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue

        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)

            current = sentence

    if current:
        chunks.append(current)

    return chunks


def update_job(job_id, **values):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(values)


def generate_chunk(
    text,
    model,
    output_file,
    speed,
    sentence_silence
):
    subprocess.run(
        [
            str(PIPER),
            "--model",
            str(model),
            "--output_file",
            str(output_file),
            "--length_scale",
            str(speed),
            "--noise_scale",
            "0.667",
            "--noise_w",
            "0.8",
            "--sentence_silence",
            str(sentence_silence),
        ],
        input=text,
        text=True,
        check=True,
    )


def process_job(
    job_id,
    text,
    project,
    voice,
    platform,
    speed,
    sentence_silence,
    filename,
):
    chunks = split_text(text)

    total = len(chunks)

    final_file = (
        PLATFORMS[platform] / filename
    )

    chunk_files = []

    try:

        update_job(
            job_id,
            status="processing",
            total_chunks=total,
            current_chunk=0,
            progress=0,
        )

        combined = AudioSegment.empty()

        for index, chunk in enumerate(chunks):

            chunk_file = (
                PLATFORMS[platform]
                / f".{job_id}-{index}.wav"
            )

            generate_chunk(
                chunk,
                VOICES[voice],
                chunk_file,
                speed,
                sentence_silence,
            )

            combined += AudioSegment.from_wav(
                chunk_file
            )

            chunk_files.append(chunk_file)

            progress = int(
                ((index + 1) / total) * 90
            )

            update_job(
                job_id,
                current_chunk=index + 1,
                progress=progress,
            )

        update_job(
            job_id,
            status="merging",
            progress=95,
        )

        combined.export(
            final_file,
            format="wav"
        )

        for chunk_file in chunk_files:
            chunk_file.unlink(
                missing_ok=True
            )

        entry = {
            "id": job_id,
            "project": project,
            "platform": platform,
            "voice": voice,
            "speed": speed,
            "sentence_silence": sentence_silence,
            "filename": filename,
            "created_at": datetime.now().isoformat(),
        }

        history = load_history()
        history.insert(0, entry)
        save_history(history)

        update_job(
            job_id,
            status="completed",
            progress=100,
            filename=filename,
        )

    except Exception as error:

        for chunk_file in chunk_files:
            chunk_file.unlink(
                missing_ok=True
            )

        if final_file.exists():
            final_file.unlink()

        update_job(
            job_id,
            status="failed",
            progress=0,
            error=str(error),
        )


@app.get("/")
def home():
    return FileResponse(HTML)


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.get("/history")
def history():
    return JSONResponse(
        load_history()
    )


@app.post("/generate")
def generate(
    text: str = Form(...),
    project: str = Form("voice"),
    voice: str = Form("ryan"),
    platform: str = Form("youtube"),
    speed: float = Form(1.08),
    sentence_silence: float = Form(0.30),
):
    if voice not in VOICES:
        voice = "ryan"

    if platform not in PLATFORMS:
        platform = "youtube"

    text = text.strip()

    if not text:
        return JSONResponse(
            {"error": "Text is required"},
            status_code=400
        )

    project = project.strip() or "voice"

    speed = max(
        0.7,
        min(speed, 1.4)
    )

    sentence_silence = max(
        0.0,
        min(sentence_silence, 1.0)
    )

    job_id = uuid.uuid4().hex

    safe_project = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "-",
        project
    ).strip("-").lower()

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )

    filename = (
        f"fazet-{platform}-{safe_project}-"
        f"{voice}-{timestamp}.wav"
    )

    with jobs_lock:
        jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "progress": 0,
            "current_chunk": 0,
            "total_chunks": 0,
        }

    worker = Thread(
        target=process_job,
        args=(
            job_id,
            text,
            project,
            voice,
            platform,
            speed,
            sentence_silence,
            filename,
        ),
        daemon=True,
    )

    worker.start()

    return {
        "job_id": job_id
    }


@app.get("/jobs/{job_id}")
def job_status(job_id: str):

    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        return JSONResponse(
            {"error": "Job not found"},
            status_code=404
        )

    return job


@app.get("/audio/{platform}/{filename}")
def audio(
    platform: str,
    filename: str
):
    if platform not in PLATFORMS:
        return JSONResponse(
            {"error": "Invalid platform"},
            status_code=400
        )

    file = (
        PLATFORMS[platform] / filename
    )

    if not file.exists():
        return JSONResponse(
            {"error": "Audio not found"},
            status_code=404
        )

    return FileResponse(
        file,
        media_type="audio/wav",
        filename=file.name,
    )


@app.delete("/history/{history_id}")
def delete_history(history_id: str):

    history = load_history()

    item = next(
        (
            x for x in history
            if x["id"] == history_id
        ),
        None
    )

    if not item:
        return JSONResponse(
            {"error": "History item not found"},
            status_code=404
        )

    platform = item.get(
        "platform",
        "youtube"
    )

    file = (
        PLATFORMS.get(
            platform,
            PLATFORMS["youtube"]
        )
        / item["filename"]
    )

    if file.exists():
        file.unlink()

    history = [
        x for x in history
        if x["id"] != history_id
    ]

    save_history(history)

    return {
        "status": "deleted"
    }
