import os
import shutil
import sqlite3
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gradio_client import Client, handle_file

INITIAL_POINTS = int(os.getenv("INITIAL_POINTS", "50"))
GENERATION_COST = int(os.getenv("GENERATION_COST", "10"))
LOCKED_WATERMARK = "Xou AI"

DB_PATH = Path(os.getenv("XOU_DB_PATH", tempfile.gettempdir())) / "xou_ai_points.db"
OUT_DIR = Path(tempfile.gettempdir()) / "xou_ai_rendered"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                points INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def get_or_create_points(user_id: str) -> int:
    clean_id = (user_id or "guest").strip()[:128]
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT points FROM users WHERE user_id = ?", (clean_id,)
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (user_id, points) VALUES (?, ?)",
                (clean_id, INITIAL_POINTS),
            )
            conn.commit()
            return INITIAL_POINTS
        return int(row[0])


def spend_points(user_id: str, cost: int) -> int:
    clean_id = (user_id or "guest").strip()[:128]
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT points FROM users WHERE user_id = ?", (clean_id,)
        ).fetchone()
        current = INITIAL_POINTS if row is None else int(row[0])
        if row is None:
            conn.execute(
                "INSERT INTO users (user_id, points) VALUES (?, ?)",
                (clean_id, current),
            )
        if current < cost:
            conn.rollback()
            raise HTTPException(
                status_code=402,
                detail=f"Недостаточно баллов: есть {current}, нужно {cost}.",
            )
        new_balance = current - cost
        conn.execute(
            "UPDATE users SET points = ? WHERE user_id = ?",
            (new_balance, clean_id),
        )
        conn.commit()
        return new_balance


def refund_points(user_id: str, amount: int) -> None:
    clean_id = (user_id or "guest").strip()[:128]
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE users SET points = points + ? WHERE user_id = ?",
            (amount, clean_id),
        )
        conn.commit()


init_db()

app = FastAPI(title="Xou AI Generator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Points-Remaining"],
)


def add_xou_watermark(input_mp4: Path, output_mp4: Path, text: str = LOCKED_WATERMARK) -> None:
    safe_text = (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )
    vf = (
        f"drawtext=text='{safe_text}':fontcolor=white@0.88:fontsize=28:"
        f"box=1:boxcolor=black@0.45:boxborderw=8:x=w-tw-24:y=h-th-24"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_mp4),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-c:a",
        "copy",
        str(output_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {proc.stderr[-500:]}")


def run_model_generation(
    prompt: str,
    space_id: str,
    api_name: Optional[str],
    photo_path: Optional[Path],
) -> Path:
    hf_token = os.getenv("HF_TOKEN") or None
    client = Client(space_id.strip(), hf_token=hf_token)
    kwargs = {"api_name": api_name.strip()} if api_name and api_name.strip() else {}

    if photo_path and photo_path.exists():
        try:
            raw = client.predict(prompt.strip(), handle_file(str(photo_path)), **kwargs)
        except TypeError:
            raw = client.predict(prompt.strip(), **kwargs)
    else:
        raw = client.predict(prompt.strip(), **kwargs)

    candidate = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
    if isinstance(candidate, dict):
        candidate = candidate.get("video") or candidate.get("path") or candidate.get("url")

    if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
        video_file = OUT_DIR / f"raw_{uuid.uuid4().hex}.mp4"
        resp = requests.get(candidate, timeout=240)
        resp.raise_for_status()
        video_file.write_bytes(resp.content)
        return video_file

    if isinstance(candidate, str) and Path(candidate).exists():
        return Path(candidate)

    raise RuntimeError(f"Неожиданный ответ модели: {raw!r}")


@app.get("/points")
async def points_endpoint(user_id: str = "guest"):
    return {
        "user_id": user_id,
        "points": get_or_create_points(user_id),
        "cost": GENERATION_COST,
    }


@app.post("/generate")
async def generate_endpoint(
    prompt: str = Form(...),
    model: Optional[str] = Form(None),
    space_id: Optional[str] = Form(None),
    user_id: str = Form("guest"),
    api_name: Optional[str] = Form(None),
    watermark: Optional[str] = Form(None),
    character_photo: Optional[UploadFile] = File(None),
):
    target_space = (space_id or model or os.getenv("DEFAULT_SPACE_ID") or "").strip()
    if not prompt.strip() or not target_space:
        raise HTTPException(status_code=400, detail="Нужны prompt и модель/space_id")

    remaining_points = spend_points(user_id, GENERATION_COST)
    work_dir = Path(tempfile.mkdtemp(prefix="xou_job_"))
    try:
        photo_file: Optional[Path] = None
        if character_photo is not None:
            photo_file = work_dir / (character_photo.filename or "character.png")
            with open(photo_file, "wb") as f:
                shutil.copyfileobj(character_photo.file, f)

        raw_video = run_model_generation(prompt, target_space, api_name, photo_file)
        final_video = OUT_DIR / f"xou_{uuid.uuid4().hex}.mp4"
        add_xou_watermark(raw_video, final_video, text=LOCKED_WATERMARK)
        return FileResponse(
            path=str(final_video),
            media_type="video/mp4",
            filename="xou_ai.mp4",
            headers={"X-Points-Remaining": str(remaining_points)},
        )
    except HTTPException:
        refund_points(user_id, GENERATION_COST)
        raise
    except Exception as exc:
        refund_points(user_id, GENERATION_COST)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
