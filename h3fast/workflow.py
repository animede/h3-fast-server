# Copyright 2026 YUZUKI (animede)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""h3-fast-server のワークフロー: 参照の切り出し、音声の分割(14.37 秒以内)、チャンクごとの生成(任意で先頭・末尾固定)、結合。

生成そのものは `backends/` のアダプタに任せる(今は diffusers-movie-server の gateway、のちに専用エンジン)。
realtime-narration-video の orchestrator(development-notes 15.26 / 15.30 / 15.35 / 15.42)から切り出した部分。
"""
from __future__ import annotations

import json
import math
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


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def default_ref_shot(n_refs: int = 1) -> str:
    """[Shot 1] の既定文。参照が複数なら全員を列挙する(<Subject N> と <Picture N> は同じ番号で対応)。"""
    if n_refs <= 1:
        return DEFAULT_REF_SHOT
    subs = _join([f"<Subject {i}>" for i in range(1, n_refs + 1)])
    pics = _join([f"<Picture {i}>" for i in range(1, n_refs + 1)])
    return f"{subs} appear together exactly as shown in {pics}, each keeping the same appearance and visual style."


def build_prompt(prompt: str = "", shot: str = "", with_audio: bool = True, n_refs: int = 1) -> str:
    """呼び出し側のプロンプトを ref2va 用に整える。公式形式ならそのまま。平文なら公式の 6 セクションに包み、
    shot(空なら無し)の一文と平文を [Shot 1] に入れる。空なら既定文(default_ref_shot)だけ。
    with_audio=False は参照が画像だけのとき(<Audio 1> の節を置かず、音は H3 が場面に合わせて作る)。
    n_refs は参照画像の枚数(<Subject N> / <Picture N> を枚数分並べる。呼び出し側の文は番号で言及する)。"""
    body = (prompt or "").strip()
    if is_official_prompt(body):
        return body
    n = max(1, int(n_refs))
    extra = SHOT[shot] if n == 1 else ""      # ショットサイズの補助は <Subject 1> 向けの文なので 1 枚のときだけ
    shot_text = " ".join(t for t in (extra, body or default_ref_shot(n)) if t)
    subs = _join([f"<Subject {i}>" for i in range(1, n + 1)])
    pics = _join([f"<Picture {i}>" for i in range(1, n + 1)])
    defs = "".join(f"<Subject {i}> is the subject shown in <Picture {i}>, with the same identity, appearance, and visual style.\n" for i in range(1, n + 1))
    keep = "".join(f"<Subject {i}> (appears in [Shot 1]): fully_preserved - the appearance and visual style of <Picture {i}> are retained exactly.\n"
                   for i in range(1, n + 1))
    if not with_audio:
        return (
            "subject_definitions:\n" + defs + "\n"
            "summary:\n"
            f"[reference generation] The target video is a single continuous shot of {subs}, with natural synchronized sound.\n\n"
            "retention_analysis:\n" + keep + "\n"
            "detailed_description:\n"
            f"The target video keeps the visual style of {pics}, in one continuous shot with no internal cut.\n"
            f"[Shot 1] {shot_text} The camera stays fixed at the same distance, keeping the same framing from the first frame to the last.\n\n"
            "overall_soundscape:\n"
            "Natural ambient sound that matches the scene.\n\n"
            "non_diegetic_music:\n"
            "N/A"
        )
    return (
        "subject_definitions:\n" + defs +
        "<Audio 1> is the supplied audio for this entire target clip and is reused as the clip's complete synchronized audio track.\n\n"
        "summary:\n"
        f"[reference generation + audio reuse] The target video is a single continuous shot of {subs}, while <Audio 1> is reused 1:1 "
        "as the synchronized audio track.\n\n"
        "retention_analysis:\n" + keep +
        "<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target clip's complete synchronized audio track.\n\n"
        "detailed_description:\n"
        f"The target video keeps the visual style of {pics}, in one continuous shot with no internal cut.\n"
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


KEYFRAME_FIT = ("pad", "cover", "stretch")


def fit_keyframe(src: Path, dst: Path, width: int, height: int, mode: str = "pad") -> Path:
    """fl2va の端点画像をキャンバスの形に合わせる。pad(既定)= 全体を収めて余白は画像を引き伸ばしてぼかした色で埋める(頭も足も落ちず形も歪まない。
    r-n-v 15.20 の「余白」と同じ考え)/ cover = 中央で切る(ResizeStep が最後のコマに行う処理と同じ)/ stretch = 引き伸ばす(ResizeStep が最初の
    コマに行う公式の処理。縦横比が違うと歪む)。"""
    from PIL import ImageFilter
    img = Image.open(src).convert("RGB")
    if mode == "stretch":
        img.resize((width, height), Image.LANCZOS).save(dst); return dst
    if mode == "cover":
        return cover_crop(src, dst, width, height)
    scale = min(width / img.width, height / img.height)
    fg = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    bg = img.resize((width, height), Image.BILINEAR).filter(ImageFilter.GaussianBlur(radius=max(8, min(width, height) // 24)))
    bg.paste(fg, ((width - fg.width) // 2, (height - fg.height) // 2))
    bg.save(dst)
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


def split_seconds(total: float, max_clip: float = MAX_CLIP_SECONDS) -> list[float]:
    """音声が無いときの分割: 合計 total 秒を max_clip 以内の等しい長さに分ける(各本は独立に作る。音も H3 が本ごとに作る)。"""
    max_clip = max(MIN_CLIP_SECONDS + 0.5, min(MAX_CLIP_SECONDS, max_clip))
    total = max(MIN_CLIP_SECONDS, total)
    n = max(1, math.ceil(total / max_clip))
    return [total / n] * n


MAX_TOTAL_SECONDS = 120.0    # 数珠つなぎの合計の上限(本数 = 合計 / clip_seconds)


def last_frame(video: Path, dst: Path) -> Path:
    """動画の最後のコマを PNG に出す(数珠つなぎで次の本の最初のコマにする)。"""
    n = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries", "stream=nb_read_frames",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout.strip() or "1")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vf", f"select='eq(n\\,{n - 1})'", "-frames:v", "1", "-update", "1", str(dst)],
                   check=True)
    return dst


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


async def run_chain_job(job: JobState, backend, work: Path, *, prompt: str | list[str], first: Path | None, last: Path | None,
                        seconds: float, width: int, height: int, steps: int | None, seed: int, vf: str | None, fit: str = "pad",
                        clip_seconds: float = DEFAULT_CLIP_SECONDS, crf: int | None = None) -> None:
    """t2va / fl2va(最初・最後のコマは任意)を、必要なら数珠つなぎで作る。
    prompt が文字列なら: 合計が 1 本の上限(MAX_T2VA_SECONDS)以内で 1 本、超えれば clip_seconds 以内の本に等分(各本に同じ文)。
    prompt が文の列なら: 本数 = 文の数で合計を等分し、本ごとにその文を使う(各本は MAX_T2VA_SECONDS 以内であること)。
    2 本目以降は前の本の最後のコマを最初のコマにして fl2va で続ける(最後の本は last があればそれで終える)。
    音は本ごとに H3 が作る(継ぎ目で切り替わる)。1 本目: first があれば fl2va、無ければ t2va。seed は本ごとに +1。"""
    try:
        if fit not in KEYFRAME_FIT:
            raise ValueError(f"fit は {KEYFRAME_FIT} から: {fit}")
        total = max(MIN_CLIP_SECONDS, min(MAX_TOTAL_SECONDS, seconds))
        if isinstance(prompt, (list, tuple)):
            texts = [t for t in prompt if t.strip()] or [""]
            pieces = [total / len(texts)] * len(texts)
            if pieces[0] > MAX_T2VA_SECONDS:
                raise ValueError(f"本ごとの長さ {pieces[0]:.2f}s が上限 {MAX_T2VA_SECONDS}s を超える(文を増やすか seconds を減らす)")
            if pieces[0] < MIN_CLIP_SECONDS:
                raise ValueError(f"本ごとの長さ {pieces[0]:.2f}s が下限 {MIN_CLIP_SECONDS}s を下回る(文を減らすか seconds を増やす)")
        else:
            pieces = [total] if total <= MAX_T2VA_SECONDS else split_seconds(total, min(clip_seconds, MAX_T2VA_SECONDS))
            texts = [prompt] * len(pieces)
        job.chunks = [ChunkState(i, sec) for i, sec in enumerate(pieces)]
        job.status = "generating"
        prompts = [build_t2va_prompt(t) for t in texts]
        first_id = await backend.upload(fit_keyframe(first, work / "first.png", width, height, fit)) if first else None
        last_id = await backend.upload(fit_keyframe(last, work / "last.png", width, height, fit)) if last else None
        prev: Path | None = None
        n = len(pieces)
        for i, sec in enumerate(pieces):
            c = job.chunks[i]; c.status = "generating"
            out = work / f"chunk-{i:03}.mp4"
            if i == 0:
                f_id = first_id
            else:
                f_id = await backend.upload(last_frame(prev, work / f"join-{i:03}.png"))
            l_id = last_id if i == n - 1 else None
            if f_id is None and l_id is None:
                res = await backend.generate_t2va(prompt=prompts[i], width=width, height=height, seconds=sec, steps=steps, seed=seed + i,
                                                  video_vf=vf, crf=crf)
            else:
                res = await backend.generate_fl2va(prompt=prompts[i], width=width, height=height, seconds=sec, steps=steps, seed=seed + i,
                                                   first_id=f_id, last_id=l_id, video_vf=vf, crf=crf)
            await backend.download(res["video_url"], out)
            c.video, c.timings, c.status = out.name, res.get("timings", {}), "done"
            prev = out
        done = [work / c.video for c in job.chunks]
        if len(done) == 1:
            (work / "result.mp4").write_bytes(done[0].read_bytes())
        else:
            concat(done, work / "result.mp4")
        job.video, job.status = "result.mp4", "done"
    except Exception as exc:  # noqa: BLE001
        job.status, job.error = "failed", str(exc)[:500]
        logger.exception("job %s failed", job.id)
    finally:
        job.finished_at = time.time()
        (work / "job.json").write_text(json.dumps(job.to_dict(), ensure_ascii=False, indent=1))


async def run_t2va_job(job: JobState, backend, work: Path, *, prompt: str | list[str], seconds: float, width: int, height: int,
                       steps: int | None, seed: int, vf: str | None, clip_seconds: float = DEFAULT_CLIP_SECONDS,
                       crf: int | None = None) -> None:
    """t2va(参照なし)。14.37 秒を超えれば数珠つなぎ(run_chain_job)。"""
    await run_chain_job(job, backend, work, prompt=prompt, first=None, last=None, seconds=seconds, width=width, height=height,
                        steps=steps, seed=seed, vf=vf, clip_seconds=clip_seconds, crf=crf)


async def run_fl2va_job(job: JobState, backend, work: Path, *, prompt: str | list[str], first: Path | None, last: Path | None, seconds: float,
                        width: int, height: int, steps: int | None, seed: int, vf: str | None, fit: str = "pad",
                        clip_seconds: float = DEFAULT_CLIP_SECONDS, crf: int | None = None) -> None:
    """fl2va(最初・最後のコマのどちらか一方でも可)。14.37 秒を超えれば数珠つなぎ(run_chain_job)。"""
    await run_chain_job(job, backend, work, prompt=prompt, first=first, last=last, seconds=seconds, width=width, height=height,
                        steps=steps, seed=seed, vf=vf, fit=fit, clip_seconds=clip_seconds, crf=crf)


async def run_job(job: JobState, backend, work: Path, *, image: Path | list[Path], audio: Path | None, width: int, height: int,
                  steps: int, seed: int, pins: str = "", vf: str | None = None, prompt: str = "", shot: str = "",
                  vocal_lock: bool = False, clip_seconds: float = DEFAULT_CLIP_SECONDS, ref_crop: bool = False,
                  seconds: float | None = None, crf: int | None = None, ref_short_edge: int | None = None) -> None:
    """1 本の仕事: 参照(と端点)を用意 → 音声を分割 → チャンクを順に生成(前の本のデコードと重なるのはバックエンド任せ)→ 結合。
    audio=None は参照が画像だけ(公式の ref2va と同じく音も H3 が作る)。長さは seconds を clip_seconds 以内の本に等分する。
    image は 1 枚か複数枚(順に <Picture 1>, <Picture 2>, …。端点固定 pins の画像は 1 枚目)。
    pins: "" = 固定なし(既定、公式の ref2va と同じ)/ "ends" = 最初の本の先頭と最後の本の末尾を参照画像で固定 /
    "all" = 全チャンクの先頭・末尾を固定(r-n-v 由来。被写体を参照の姿勢へ戻すので、動きのある内容には向かない)。
    ref_crop: 参照をキャンバスの縦横比に中央で切ってから渡す(r-n-v 由来。既定 off = 公式・movie-server と同じく切らずに渡す)。
    ref_short_edge: 参照画像の短辺(None = プロファイルの既定 768。大きいほど顔が参照に似る)。"""
    try:
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        refs = []
        for k, src in enumerate(images):
            dst = work / ("reference.png" if k == 0 else f"reference-{k}.png")
            if ref_crop:
                refs.append(crop_to_aspect(src, dst, width, height))
            else:
                Image.open(src).convert("RGB").save(dst); refs.append(dst)
        image = images[0]
        if pins not in PINS:
            raise ValueError(f"pins は {PINS} から: {pins}")
        if audio is not None:
            wav = to_wav(audio, work / "audio.wav")
            pieces = split_audio(wav, work, clip_seconds)
        else:
            pieces = [(None, sec) for sec in split_seconds(seconds or DEFAULT_CLIP_SECONDS, clip_seconds)]
            vocal_lock = False
        full_prompt = build_prompt(prompt, shot, with_audio=audio is not None, n_refs=len(refs))
        job.chunks = [ChunkState(i, sec) for i, (_, sec) in enumerate(pieces)]
        job.status = "generating"
        ref_ids = [await backend.upload(r) for r in refs]
        end_id = await backend.upload(fit_keyframe(image, work / "endpoint.png", width, height, "pad")) if pins else None
        last = len(pieces) - 1
        for i, (cwav, sec) in enumerate(pieces):
            c = job.chunks[i]
            c.status = "generating"
            try:
                aud_id = await backend.upload(cwav) if cwav is not None else None
                first = end_id if (pins == "all" or (pins == "ends" and i == 0)) else None
                tail = end_id if (pins == "all" or (pins == "ends" and i == last)) else None
                res = await backend.generate_ref2va(prompt=full_prompt, width=width, height=height, seconds=sec, steps=steps,
                                                    seed=seed + i, ref_ids=ref_ids, audio_id=aud_id,
                                                    first_frame_id=first, last_frame_id=tail, video_vf=vf, vocal_lock=vocal_lock, crf=crf,
                                                    ref_short_edge=ref_short_edge)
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
