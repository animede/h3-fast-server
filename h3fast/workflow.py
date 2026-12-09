"""h3-fast-engine のワークフロー: 参照の切り出し、音声の分割(14.37 秒以内)、チャンクごとの生成(任意で先頭・末尾固定)、結合。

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
MAX_CLIP_SECONDS = 14.37     # ref2va のチャンク長の上限(長さの級 7.25 / 10 / 14.37)
DEFAULT_CLIP_SECONDS = 7.25  # ref2va のチャンク長の既定。14.37 秒 1 本は中ほどで構図が崩れる(design.md「顔のアップに寄る要因」)ので 7.25 に分ける。clip_seconds で変更可
MAX_T2VA_SECONDS = 14.37     # t2va の 1 本の上限(長さの級 52 / 72 / 102 潜在 = 7.25 / 10 / 14.37s。H3 は 360 コマまで。形との予算は engine が検査)
MIN_CLIP_SECONDS = 2.3       # バックエンドの下限(56 コマ)
# ref2va のプロンプトは呼び出し側が書く。エンジンは発話・顔の文を足さない(r-n-v 由来の文は顔の無い参照でも顔のアップを呼ぶ。
# design.md「顔のアップに寄る要因」)。ただし **H3 公式の 6 セクション形式**(subject_definitions / summary / retention_analysis /
# detailed_description / overall_soundscape / non_diegetic_music、<Subject 1> <Picture 1> <Audio 1> のラベル)で書かれていなければ、
# その形に包む: 平文のままだと 14.37 秒の 1 本で構図が中ほどで崩れるが、公式形式なら構図の語が無くても被写体が最後まで保たれた
# (12-09 夜、同節)。呼び出し側の文は [Shot 1] の本文になる。
OFFICIAL_SECTIONS = ("subject_definitions:", "detailed_description:", "integrated_multimodal_description:")
DEFAULT_REF_SHOT = "<Subject 1> appears exactly as shown in <Picture 1>, keeping the same appearance, framing and visual style."
# ショットサイズの補助(任意、肯定形で [Shot 1] の本文に足す。否定形は逆効果)。既定は足さない。
SHOT = {
    "": "",
    "full": "A full shot shows <Subject 1> from head to feet, the whole body visible at the same size for the entire shot.",
    "waist": "A medium shot shows <Subject 1> from the waist up, at the same size for the entire shot.",
    "chest": "A close-up shows <Subject 1> from the chest up, the face large in the upper half of the frame.",
}
PINS = ("", "ends", "all")


def is_official_prompt(prompt: str) -> bool:
    return any(k in prompt for k in OFFICIAL_SECTIONS)


def build_t2va_prompt(prompt: str) -> str:
    """t2va 用。公式の 3 項目(integrated_multimodal_description / overall_soundscape / non_diegetic_music)でなければ、その形に包む
    (平文は [Shot 1] の本文)。"""
    body = prompt.strip()
    if is_official_prompt(body):
        return body
    return (f"integrated_multimodal_description: [Shot 1] {body}\n\n"
            "overall_soundscape: Natural ambient sound that matches the scene.\n\n"
            "non_diegetic_music: N/A")


def build_prompt(prompt: str = "", shot: str = "") -> str:
    """呼び出し側のプロンプトを ref2va 用に整える。公式形式ならそのまま。平文なら公式の 6 セクションに包み、
    shot(空なら無し)の一文と平文を [Shot 1] に入れる。空なら DEFAULT_REF_SHOT だけ。"""
    body = (prompt or "").strip()
    if is_official_prompt(body):
        return body
    extra = SHOT[shot]
    shot_text = " ".join(t for t in (extra, body or DEFAULT_REF_SHOT) if t)
    return (
        "subject_definitions:\n"
        "<Subject 1> is the subject shown in <Picture 1>, with the same identity, appearance, and visual style.\n"
        "<Audio 1> is the supplied audio for this entire target clip and is reused as the clip's complete synchronized audio track.\n\n"
        "summary:\n"
        "[reference generation + audio reuse] The target video is a single continuous shot of <Subject 1>, while <Audio 1> is reused 1:1 "
        "as the synchronized audio track.\n\n"
        "retention_analysis:\n"
        "<Subject 1> (appears in [Shot 1]): fully_preserved - the appearance and visual style of <Picture 1> are retained exactly.\n"
        "<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target clip's complete synchronized audio track.\n\n"
        "detailed_description:\n"
        "The target video keeps the visual style of <Picture 1>, in one continuous shot with no internal cut.\n"
        f"[Shot 1] {shot_text} The camera stays fixed at the same distance, keeping the same framing from the first frame to the last.\n\n"
        "overall_soundscape:\n"
        "The audio of <Audio 1> continues throughout the clip.\n\n"
        "non_diegetic_music:\n"
        "N/A"
    )


def crop_to_aspect(src: Path, dst: Path, width: int, height: int) -> Path:
    """参照画像をキャンバスの縦横比に中央で切り出す(元の解像度のまま)。r-n-v 由来(参照=顔、縦長キャンバスで顔を大きく保つ)。
    汎用には向かない: 正方形の全身画を 16:9 に切ると頭と足が落ち、モデルは欠けた顔を補って顔アップへ流れる(2026-12-09 実測、
    movie-server は切らずに渡して流れない)。既定では使わず、ref_crop=True のときだけ。"""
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
        res = await backend.generate_t2va(prompt=build_t2va_prompt(prompt), width=width, height=height, seconds=sec, steps=steps, seed=seed,
                                          video_vf=vf)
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
                  steps: int, seed: int, pins: str = "", vf: str | None = None, prompt: str = "", shot: str = "",
                  vocal_lock: bool = False, clip_seconds: float = DEFAULT_CLIP_SECONDS, ref_crop: bool = False) -> None:
    """1 本の仕事: 参照(と端点)を用意 → 音声を分割 → チャンクを順に生成(前の本のデコードと重なるのはバックエンド任せ)→ 結合。
    pins: "" = 固定なし(既定、公式の ref2va と同じ)/ "ends" = 最初の本の先頭と最後の本の末尾を参照画像で固定 /
    "all" = 全チャンクの先頭・末尾を固定(r-n-v 由来。被写体を参照の姿勢へ戻すので、動きのある内容には向かない)。
    ref_crop: 参照をキャンバスの縦横比に中央で切ってから渡す(r-n-v 由来。既定 off = 公式・movie-server と同じく切らずに渡す)。"""
    try:
        if ref_crop:
            ref = crop_to_aspect(image, work / "reference.png", width, height)
        else:
            ref = work / "reference.png"
            Image.open(image).convert("RGB").save(ref)
        if pins not in PINS:
            raise ValueError(f"pins は {PINS} から: {pins}")
        wav = to_wav(audio, work / "audio.wav")
        pieces = split_audio(wav, work, clip_seconds)
        job.chunks = [ChunkState(i, sec) for i, (_, sec) in enumerate(pieces)]
        job.status = "generating"
        ref_id = await backend.upload(ref)
        end_id = await backend.upload(cover_crop(image, work / "endpoint.png", width, height)) if pins else None
        last = len(pieces) - 1
        for i, (cwav, sec) in enumerate(pieces):
            c = job.chunks[i]
            c.status = "generating"
            try:
                aud_id = await backend.upload(cwav)
                first = end_id if (pins == "all" or (pins == "ends" and i == 0)) else None
                tail = end_id if (pins == "all" or (pins == "ends" and i == last)) else None
                res = await backend.generate_ref2va(prompt=build_prompt(prompt, shot), width=width, height=height, seconds=sec, steps=steps,
                                                    seed=seed + i, ref_id=ref_id, audio_id=aud_id,
                                                    first_frame_id=first, last_frame_id=tail, video_vf=vf, vocal_lock=vocal_lock)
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
