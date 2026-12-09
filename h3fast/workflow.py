"""h3-fast-engine のワークフロー: 参照の切り出し、音声の分割(7.29 秒以内)、チャンクごとの生成(先頭・末尾固定)、結合。

生成そのものは `backends/` のアダプタに任せる(今は diffusers-movie-server の gateway、のちに専用エンジン)。
realtime-narration-video の orchestrator(development-notes 15.26 / 15.30 / 15.35 / 15.42)から切り出した部分。
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

FPS = 24
MAX_CLIP_SECONDS = 14.37     # ref2va のチャンク長の既定(1 本の上限。15 秒までの WAV は 1 本で作る)。短い級に揃えたいときは clip_seconds で 7.25 / 10 を指定
MAX_T2VA_SECONDS = 14.37     # t2va の 1 本の上限(長さの級 52 / 72 / 102 潜在 = 7.25 / 10 / 14.37s。H3 は 360 コマまで。形との予算は engine が検査)
MIN_CLIP_SECONDS = 2.3       # バックエンドの下限(56 コマ)
# プロンプトは「画角」の句だけ差し替える。r-n-v 由来の文は「Medium shot: head, shoulders and chest visible」と胸上を明示していて、
# 全身の参照でも胸上に寄ってしまう(端点固定で全身に戻るので、途中で寄って戻る)。
_PROMPT_BASE = ("The person in the reference image speaks naturally to the camera, front-facing or three-quarter view. "
                "The lips, teeth, and jaw move in sync with the supplied speech audio and rest closed in silence. "
                "Preserve the exact identity and appearance of the reference. Keep the head and body nearly still. "
                "Allow only tiny natural blinking and breathing. No hand gestures, nodding, swaying, broad poses, or "
                "exaggerated facial expressions. Stable camera. Keep the exact background, lighting and clothing of the reference "
                "image. ")
FRAMING = {
    "auto": ("Framed exactly like the reference image: the same crop and the same camera distance as the reference, "
             "the camera does not zoom in or push in."),
    "medium": ("Medium shot framed exactly like the reference image: head, shoulders and chest visible, same camera "
               "distance as the reference, the camera does not zoom in or push in."),
    "full": ("Full body shot framed exactly like the reference image: the whole body from head to feet stays visible, "
             "the figure keeps the same size and position in the frame as in the reference, the camera does not zoom in, "
             "push in, or crop to the face."),
}
PROMPT = _PROMPT_BASE + FRAMING["medium"]   # 互換(r-n-v と同じ文)


def build_prompt(framing: str = "auto") -> str:
    return _PROMPT_BASE + FRAMING[framing]


def crop_to_aspect(src: Path, dst: Path, width: int, height: int) -> Path:
    """参照画像をキャンバスの縦横比に中央で切り出す(元の解像度のまま)。ref2va は参照の縦横比で構図を再現するので、
    これが無いと縦長キャンバスで顔が小さくなる(15.26)。"""
    img = Image.open(src).convert("RGB")
    w, h = img.size
    ratio = width / height
    if w / h > ratio:
        nw, nh = round(h * ratio), h
    else:
        nw, nh = w, round(w / ratio)
    x, y = (w - nw) // 2, (h - nh) // 2
    img.crop((x, y, x + nw, y + nh)).save(dst)
    return dst


def cover_crop(src: Path, dst: Path, width: int, height: int) -> Path:
    """キャンバス寸法そのものに合わせる(端点画像用)。"""
    img = Image.open(src).convert("RGB")
    w, h = img.size
    scale = max(width / w, height / h)
    img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    w, h = img.size
    x, y = (w - width) // 2, (h - height) // 2
    img.crop((x, y, x + width, y + height)).save(dst)
    return dst


def to_wav(src: Path, dst: Path, rate: int = 24000) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(dst)], check=True)
    return dst


def split_audio(src: Path, out_dir: Path, max_clip: float = MAX_CLIP_SECONDS) -> list[tuple[Path, float]]:
    """音声を max_clip 以内のチャンクに分ける。境界は「上限の手前 2 秒の中で最も静かな 20ms」。
    最後のチャンクが MIN_CLIP_SECONDS 未満なら前へ寄せる。戻り値: [(wav, 秒)]。"""
    max_clip = max(MIN_CLIP_SECONDS + 0.5, min(MAX_CLIP_SECONDS, max_clip))
    with wave.open(str(src)) as w:
        rate, n = w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(n), np.int16)
    total = n / rate
    hop = int(rate * 0.02)
    rms = np.sqrt(np.convolve((data.astype(np.float32) ** 2), np.ones(hop) / hop, mode="same") + 1e-9)
    cuts = [0]
    while total - cuts[-1] > max_clip:
        lo = int((cuts[-1] + max(MIN_CLIP_SECONDS, max_clip - 2.0)) * rate)
        hi = int((cuts[-1] + max_clip) * rate)
        cut = lo + int(np.argmin(rms[lo:hi]))
        cuts.append(cut / rate)
    cuts.append(total)
    if len(cuts) > 2 and cuts[-1] - cuts[-2] < MIN_CLIP_SECONDS:
        cuts.pop(-2)
    out = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        seg = data[int(a * rate):int(b * rate)]
        path = out_dir / f"chunk-{i:03}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(seg.tobytes())
        out.append((path, max(MIN_CLIP_SECONDS, len(seg) / rate)))
    return out


def concat(parts: list[Path], dst: Path) -> Path:
    lst = dst.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dst)], capture_output=True)
    if r.returncode:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-crf", "16",
                        "-preset", "veryfast", "-c:a", "aac", str(dst)], check=True)
    return dst


@dataclass
class ChunkState:
    index: int
    seconds: float
    status: str = "queued"       # queued / generating / done / failed
    video: str | None = None
    timings: dict = field(default_factory=dict)
    error: str | None = None


@dataclass
class JobState:
    id: str
    status: str = "preparing"    # preparing / generating / done / failed
    chunks: list[ChunkState] = field(default_factory=list)
    video: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {"id": self.id, "status": self.status, "video": self.video, "started_at": self.started_at,
                "finished_at": self.finished_at, "error": self.error,
                "chunks": [c.__dict__ for c in self.chunks]}


async def run_t2va_job(job: JobState, backend, work: Path, *, prompt: str, seconds: float, width: int, height: int,
                       steps: int | None, seed: int, vf: str | None) -> None:
    """t2va の 1 本(参照なし、音声も H3 が作る)。長さは 1 本の上限(MAX_T2VA_SECONDS)に丸める。vf は mux の -vf(hqdn3d や配信サイズへの拡縮)。"""
    try:
        sec = max(MIN_CLIP_SECONDS, min(MAX_T2VA_SECONDS, seconds))
        job.chunks = [ChunkState(0, sec)]
        job.status = "generating"; c = job.chunks[0]; c.status = "generating"
        res = await backend.generate_t2va(prompt=prompt, width=width, height=height, seconds=sec, steps=steps, seed=seed, video_vf=vf)
        out = work / "chunk-000.mp4"
        await backend.download(res["video_url"], out)
        (work / "result.mp4").write_bytes(out.read_bytes())
        c.video, c.timings, c.status = out.name, res.get("timings", {}), "done"
        job.video, job.status = "result.mp4", "done"
    except Exception as exc:  # noqa: BLE001
        job.status, job.error = "failed", str(exc)[:500]
        logger.exception("job %s failed", job.id)
    finally:
        job.finished_at = time.time()
        (work / "job.json").write_text(json.dumps(job.to_dict(), ensure_ascii=False, indent=1))


async def run_job(job: JobState, backend, work: Path, *, image: Path, audio: Path, width: int, height: int,
                  steps: int, seed: int, pin_all: bool, vf: str | None, framing: str = "auto",
                  clip_seconds: float = MAX_CLIP_SECONDS) -> None:
    """1 本の仕事: 参照と端点を用意 → 音声を分割 → チャンクを順に生成(前の本のデコードと重なるのはバックエンド任せ)→ 結合。"""
    try:
        ref = crop_to_aspect(image, work / "reference.png", width, height)
        endpoint = cover_crop(image, work / "endpoint.png", width, height)
        wav = to_wav(audio, work / "audio.wav")
        pieces = split_audio(wav, work, clip_seconds)
        job.chunks = [ChunkState(i, sec) for i, (_, sec) in enumerate(pieces)]
        job.status = "generating"
        ref_id, end_id = await backend.upload(ref), await backend.upload(endpoint)
        last = len(pieces) - 1
        for i, (cwav, sec) in enumerate(pieces):
            c = job.chunks[i]
            c.status = "generating"
            try:
                aud_id = await backend.upload(cwav)
                first = end_id if (pin_all or i == 0) else None
                tail = end_id if (pin_all or i == last) else None
                res = await backend.generate_ref2va(prompt=build_prompt(framing), width=width, height=height, seconds=sec, steps=steps,
                                                    seed=seed + i, ref_id=ref_id, audio_id=aud_id,
                                                    first_frame_id=first, last_frame_id=tail, video_vf=vf)
                out = work / f"chunk-{i:03}.mp4"
                await backend.download(res["video_url"], out)
                c.video, c.timings, c.status = out.name, res.get("timings", {}), "done"
            except Exception as exc:  # noqa: BLE001 - 1 本の失敗で全体を止めない
                c.status, c.error = "failed", str(exc)[:300]
                logger.warning("chunk %d failed: %s", i, exc)
        done = [work / c.video for c in job.chunks if c.status == "done"]
        if not done:
            raise RuntimeError("全チャンクが失敗しました")
        concat(done, work / "result.mp4")
        job.video, job.status = "result.mp4", "done"
    except Exception as exc:  # noqa: BLE001
        job.status, job.error = "failed", str(exc)[:500]
        logger.exception("job %s failed", job.id)
    finally:
        job.finished_at = time.time()
        (work / "job.json").write_text(json.dumps(job.to_dict(), ensure_ascii=False, indent=1))
