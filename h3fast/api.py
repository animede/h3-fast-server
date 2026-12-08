"""h3-fast-engine のデモ用 API と GUI(薄い)。t2va(文章 → 映像 + 音声)と ref2va(参照画像 + 音声 → 口の合った動画)。
起動: ./run_demo.sh(:8795)。生成は backends/native.py(同プロセスの常駐エンジン)。"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from h3fast import workflow

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("H3FAST_DATA_DIR", ROOT / "data"))
DATA.mkdir(parents=True, exist_ok=True)
TTS_URL = os.getenv("TTS_URL", "http://127.0.0.1:10101")
TTS_SPEAKER = int(os.getenv("TTS_SPEAKER_ID", "888753760"))
CANVASES = {"352x640": (352, 640), "640x352": (640, 352)}

app = FastAPI(title="h3-fast-engine demo")
BACKEND_KIND = os.getenv("H3FAST_BACKEND", "native")  # native = 同プロセスの常駐エンジン / gateway = diffusers-movie-server 経由(暫定)
if BACKEND_KIND == "native":
    from h3fast.backends.native import NativeBackend

    backend = NativeBackend(data_dir=DATA)
else:
    from h3fast.backends.gateway import GatewayBackend

    backend = GatewayBackend()
jobs: dict[str, workflow.JobState] = {}


@app.on_event("startup")
async def _startup():
    if BACKEND_KIND == "native":
        info = await asyncio.to_thread(backend.load)
        logging.getLogger(__name__).info("native engine loaded: %s", info)
        if os.getenv("H3FAST_WARMUP", "1") == "1":
            await asyncio.to_thread(backend.engine.warmup)


async def synthesize(text: str, out: Path) -> Path:
    async with httpx.AsyncClient(timeout=120) as c:
        q = await c.post(f"{TTS_URL}/audio_query", params={"speaker": TTS_SPEAKER, "text": text})
        q.raise_for_status()
        s = await c.post(f"{TTS_URL}/synthesis", params={"speaker": TTS_SPEAKER}, json=q.json())
        s.raise_for_status()
    out.write_bytes(s.content)
    return out


@app.get("/", response_class=HTMLResponse)
async def index():
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.post("/api/jobs")
async def create_job(mode: str = Form("t2va"), prompt: str = Form(""), seconds: float = Form(5.0),
                     image: UploadFile | None = File(None), audio: UploadFile | None = File(None), text: str = Form(""),
                     canvas: str = Form("352x640"), steps: int | None = Form(None), seed: int = Form(1004),
                     pin_all: bool = Form(False), nr: bool = Form(False), framing: str = Form("auto")):
    """mode=t2va: prompt + seconds → 映像 + 音声(H3 が音声も作る)。mode=ref2va: 参照画像 + 音声(または文章 → TTS)→ 口の合った動画
    (固定・hqdn3d・画角はトーキングヘッド向けの任意指定、既定 off)。"""
    if canvas not in CANVASES:
        raise HTTPException(400, f"canvas は {list(CANVASES)} から")
    w, h = CANVASES[canvas]
    job_id = uuid.uuid4().hex[:12]
    work = DATA / job_id
    if mode == "t2va":
        if not prompt.strip():
            raise HTTPException(400, "prompt が必要です")
        work.mkdir(parents=True)
        (work / "prompt.txt").write_text(prompt, encoding="utf-8")
        job = workflow.JobState(job_id)
        jobs[job_id] = job
        asyncio.create_task(workflow.run_t2va_job(job, backend, work, prompt=prompt.strip(), seconds=seconds, width=w, height=h,
                                                  steps=steps, seed=seed, nr="hqdn3d=0:0:4:4" if nr else None))
        return job.to_dict()
    if mode != "ref2va":
        raise HTTPException(400, "mode は t2va / ref2va")
    if image is None:
        raise HTTPException(400, "ref2va には参照画像が必要です")
    if framing not in workflow.FRAMING:
        raise HTTPException(400, f"framing は {list(workflow.FRAMING)} から")
    if audio is None and not text.strip():
        raise HTTPException(400, "音声ファイルか文章のどちらかが必要です")
    work.mkdir(parents=True)
    img = work / f"image{Path(image.filename or 'x.png').suffix or '.png'}"
    img.write_bytes(await image.read())
    if audio is not None:
        aud = work / f"input{Path(audio.filename or 'x.wav').suffix or '.wav'}"
        aud.write_bytes(await audio.read())
    else:
        aud = await synthesize(text.strip(), work / "tts.wav")
    job = workflow.JobState(job_id)
    jobs[job_id] = job
    asyncio.create_task(workflow.run_job(job, backend, work, image=img, audio=aud, width=w, height=h, steps=steps or 3, seed=seed,
                                         pin_all=pin_all, nr="hqdn3d=0:0:4:4" if nr else None, framing=framing))
    return job.to_dict()


@app.get("/api/debug/mem")
async def debug_mem():
    if BACKEND_KIND != "native":
        raise HTTPException(400, "native backend only")
    return backend.engine.mem_report()


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.to_dict()


@app.get("/api/jobs/{job_id}/video")
async def get_video(job_id: str):
    path = DATA / job_id / "result.mp4"
    if not path.is_file():
        raise HTTPException(404, "not ready")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/chunks/{index}")
async def get_chunk(job_id: str, index: int):
    path = DATA / job_id / f"chunk-{index:03}.mp4"
    if not path.is_file():
        raise HTTPException(404, "not ready")
    return FileResponse(path, media_type="video/mp4")
