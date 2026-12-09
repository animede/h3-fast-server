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

from h3fast import config as C
from h3fast import workflow

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("H3FAST_DATA_DIR", ROOT / "data"))
DATA.mkdir(parents=True, exist_ok=True)
TTS_URL = os.getenv("TTS_URL", "http://127.0.0.1:10101")
TTS_SPEAKER = int(os.getenv("TTS_SPEAKER_ID", "888753760"))


def parse_canvas(canvas: str) -> tuple[int, int]:
    """"幅x高さ"。32 の倍数なら自由(1 クリップの予算との照合は engine が行う)。"""
    try:
        w, h = (int(v) for v in canvas.lower().split("x"))
    except ValueError:
        raise HTTPException(400, f"canvas は 幅x高さ(例 352x640、768x448)。{canvas!r} は不可") from None
    if w % 32 or h % 32 or w < 256 or h < 256:
        raise HTTPException(400, f"幅・高さは 32 の倍数で 256 以上({canvas} は不可)")
    return w, h

def resolve_canvas(preset: str, canvas: str) -> tuple[int, int, str | None]:
    """preset(例 16:9-768)があればその生成の形と配信サイズへの拡縮フィルタ、無ければ canvas("幅x高さ")を 32 の倍数として使う。
    戻り値 (幅, 高さ, mux の scale フィルタ or None)。"""
    if preset:
        pr = C.PRESETS.get(preset)
        if pr is None:
            raise HTTPException(400, f"preset は {list(C.PRESETS)} から({preset!r} は不可)")
        return pr.gen[0], pr.gen[1], pr.scale_vf
    w, h = parse_canvas(canvas)
    return w, h, None


def compose_vf(*parts: str | None) -> str | None:
    vf = ",".join(p for p in parts if p)
    return vf or None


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
                     canvas: str = Form("352x640"), preset: str = Form(""), steps: int | None = Form(None), seed: int = Form(1004),
                     pins: str = Form(""), nr: bool = Form(False), shot: str = Form(""), vocal_lock: bool = Form(False),
                     clip_seconds: float = Form(workflow.DEFAULT_CLIP_SECONDS), ref_crop: bool = Form(False)):
    """mode=t2va: prompt + seconds → 映像 + 音声(H3 が音声も作る)。mode=ref2va: 参照画像 + 音声(または文章 → TTS)+ prompt → 動画。
    prompt は H3 公式の形式(t2va は 3 項目、ref2va は 6 セクション)ならそのまま、平文なら公式の形に包む([Shot 1] の本文になる。
    ref2va で空なら参照の被写体を保つ一文だけ。エンジンは発話・顔の文を足さない)。
    shot は肯定形のショットサイズの補助(""=足さない / full / waist / chest)。vocal_lock は音声潜在の固定(発話の口の同期向け、既定 off)。
    pins は参照画像による先頭・末尾の固定(""=なし / ends / all、workflow.run_job 参照)、ref_crop は参照をキャンバスの縦横比に切る、nr は hqdn3d。いずれも既定 off。
    形は preset(16:9-768 など。配信サイズへ mux で拡縮)か canvas(幅x高さ、32 の倍数)で指定する。preset があれば canvas は無視。
    ref2va の音声は clip_seconds(既定 7.25、上限 14.37。長い 1 本は中ほどで構図が崩れやすい)ごとに分けて作る。形との予算は engine が検査する(1280 は 7.25 まで等)。"""
    w, h, scale_vf = resolve_canvas(preset, canvas)
    vf = compose_vf("hqdn3d=0:0:4:4" if nr else None, scale_vf)
    job_id = uuid.uuid4().hex[:12]
    work = DATA / job_id
    if mode == "t2va":
        if not prompt.strip():
            raise HTTPException(400, "prompt が必要です")
        work.mkdir(parents=True)
        (work / "prompt.txt").write_text(workflow.build_t2va_prompt(prompt), encoding="utf-8")
        job = workflow.JobState(job_id)
        jobs[job_id] = job
        asyncio.create_task(workflow.run_t2va_job(job, backend, work, prompt=prompt.strip(), seconds=seconds, width=w, height=h,
                                                  steps=steps, seed=seed, vf=vf))
        return job.to_dict()
    if mode != "ref2va":
        raise HTTPException(400, "mode は t2va / ref2va")
    if image is None:
        raise HTTPException(400, "ref2va には参照画像が必要です")
    if shot not in workflow.SHOT:
        raise HTTPException(400, f"shot は {list(workflow.SHOT)} から")
    if pins not in workflow.PINS:
        raise HTTPException(400, f"pins は {list(workflow.PINS)} から")
    if audio is None and not text.strip():
        raise HTTPException(400, "音声ファイルか文章のどちらかが必要です")
    work.mkdir(parents=True)
    (work / "prompt.txt").write_text(workflow.build_prompt(prompt, shot), encoding="utf-8")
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
                                         pins=pins, vf=vf, prompt=prompt, shot=shot, vocal_lock=vocal_lock,
                                         clip_seconds=clip_seconds, ref_crop=ref_crop))
    return job.to_dict()


@app.get("/api/presets")
async def list_presets():
    """画角のプリセット一覧(生成の形 canvas、配信サイズ out、このプロファイルで使える最長秒 max_seconds。None は予算外)。"""
    return C.presets(backend.profile if BACKEND_KIND == "native" else C.PROFILES["32gb-blackwell"])


@app.post("/api/prepare")
async def prepare(canvas: str = Form("352x640"), preset: str = Form(""), seconds: float = Form(7.25)):
    """形・長さを指定した時点で Sol の実行体を作っておく(生成の前に済ませると初回の 1〜3s、初めての形の 40〜90s が生成に乗らない)。"""
    if BACKEND_KIND != "native":
        raise HTTPException(400, "native backend only")
    w, h, _ = resolve_canvas(preset, canvas)
    try:
        return await backend.prepare(width=w, height=h, seconds=seconds)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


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
