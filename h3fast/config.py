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
"""h3-fast-server の固定プロファイル。部品モジュール(sol / lora / quant / prompt)は移植元の名残で環境変数を読むので、
それらを import する前にここで既定値を入れる(ユーザーの環境変数があればそちらが勝つ)。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "MiniMaxAI/MiniMax-H3"
PRUNED_REPO = "multimodalart/MiniMax-H3-Pruned"
LORA_REPO = "lightx2v/Minimax-h3-Turbo"
# ref2va の蒸留 LoRA(Profile.lora_ref で選ぶ。H3FAST_LORA_REF で上書き): (ファイル, 強度)
#   4step: 2 回評価で最速。被写体(顔)に寄りやすく、全身を明記しても二重像が出る seed がある(design.md「顔のアップに寄る要因」)
#   8step: 同じ 2 回評価で構図を守る(肯定形のショットサイズに従う)。強度は metadata の alpha/rank
LORA_REF_FILES = {
    "4step": ("minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", 0.05),     # metadata 0.0625 × 0.8
    "8step": ("minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors", 0.0625),
}
LORA_FILE_BASE = "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"   # t2va / fl2va 用(t2v 専用の蒸留 LoRA は無い)
FPS = 24
VIDEO_SHIFT_REF = 12.0    # ref2v 768p LoRA は配布既定のまま
VIDEO_SHIFT_BASE = 6.0    # fl2v 768p LoRA は映像 shift 6 で蒸留されている(movie-server の H3_TURBO_VIDEO_SHIFT_BASE と同じ規則)


@dataclass(frozen=True)
class Profile:
    name: str
    width: int                          # 既定の形(起動時の Sol 暖機と warmup)
    height: int
    # 形(幅・高さ)は 32 の倍数なら自由。Sol の実行体は (T,H,W) ごとに 1 つで、1 つだけ常駐し形が変わると作り直す(1〜3s)。
    # 起動時に暖機する (幅, 高さ, 秒)。最後の 1 つが常駐する(既定の形を最後に)。初めての形は Triton の自動調整で 40〜90s かかり
    # 一時メモリも +3.5〜5GB 乗るので、使う形はここか /api/prepare で生成の前に済ませておく。
    prewarm: tuple = ((640, 352, 7.25), (352, 640, 7.25))
    steps: int = 3                      # ref2va: 評価 2 回(4 step 用 LoRA、強度 0.8)
    t2va_steps: int = 5                 # t2va / fl2va: 評価 4 回(fl2v 4 step LoRA の設計値。3 回は破綻が出る)
    max_seconds: float = 14.37          # 1 クリップの上限(H3 は 360 コマまで → 17k+5 に揃えて 345 コマ = 14.375s)。長さの級で Sol の固定長を選ぶ
    min_seconds: float = 2.3            # 56 コマ
    # 長さの級: (上限秒, Sol の固定長 T)。クリップはその級の T に詰めて復号する(級が同じなら作り直しなし)
    length_classes: tuple = ((7.25, 52), (10.0, 72), (14.37, 102))   # 175 / 243 / 345 コマ
    # 1 クリップの予算(潜在/コマ × T)。3520×52 = 1280×704 の 7.25 秒(実測ピーク 28.5GB、時間分割あり)。これ以上は 32GB で未確認。
    # 1024×768 7.25s(159,744)は 25.9GB、1024×576 7.25s(119,808)は 24.4GB(2026-12-09)
    max_tokens: int = 3520 * 52
    vram_timeshare: bool = True         # denoise の間は Sol の作業領域を解放し、decode の間は transformer を退避する(ピーク −4〜12GB、+0.5s)
    ref_short_edge: int = 768
    quant: str = "ck-nvfp4"             # transformer_ref
    base_quant: str = "ck-w4a8"         # transformer(base)。NVFP4 化は bf16 pruned base の取得が要る(段階 B)
    nvfp4_keep_w4a8_layers: str = "attn.to_q,attn.to_k,attn.to_v"
    lora_ref: str = "8step"             # LORA_REF_FILES のキー(2026-12-09: 構図を守る 8step を既定に。4step は H3FAST_LORA_REF=4step)
    attn_backend: str = "sage"
    video_vf: str | None = None         # 既定はフィルタ無し(hqdn3d はトーキングヘッド向けの任意指定)
    te_stream_window: int = 2

    @property
    def lora_file_ref(self) -> str:
        return LORA_REF_FILES[self.lora_ref][0]

    @property
    def lora_scale(self) -> float:
        return LORA_REF_FILES[self.lora_ref][1]

    def pad_t_for(self, seconds: float) -> int:
        """この長さのクリップを復号する Sol の固定長 T(長さの級)。"""
        n_lat = num_frames_to_latents(seconds_to_num_frames(seconds, self))
        for _sec, t in self.length_classes:
            if t >= n_lat:
                return t
        raise ValueError(f"{seconds}s は長さの級 {self.length_classes} に収まらない")

    @property
    def sol_pad_t(self) -> int:
        return self.length_classes[0][1]

    @property
    def sol_prewarm(self) -> str:
        return ",".join(f"{self.pad_t_for(sec)}x{h // 16}x{w // 16}" for w, h, sec in self.prewarm)


PROFILES = {
    "32gb-blackwell": Profile("32gb-blackwell", 352, 640),
    "32gb-blackwell-landscape": Profile("32gb-blackwell-landscape", 640, 352),
}


# VRAM の大きさ → 1 クリップの予算(潜在トークン = 幅/16 × 高さ/16 × Sol の固定長 T)。
# 常駐 22.7GB に denoise の活性化がトークン数に応じて乗る(実測は docs/design.md「VRAM の大きさに応じた予算」)。
# 上限の形の例: 3520 = 1280×704 / 704×1280、4800 = 1280×960、3072 = 1024×768。T は 52 / 72 / 102(7.25 / 10 / 14.37s)。
VRAM_BUDGETS: tuple[tuple[float, int], ...] = (
    (32.0, 3520 * 52),     # 1280×704 7.25s(ピーク 28.8GB、30GiB の模擬で通る)
    (48.0, 3520 * 102),    # 1280×704 14.37s
    (64.0, 4800 * 102),    # 1280×960 14.37s
    (80.0, 4800 * 102),
    (96.0, 4800 * 102),
)


def detect_vram_gib() -> float | None:
    """使える VRAM(GiB)。H3FAST_VRAM_GIB で上書き、H3FAST_VRAM_CAP_GIB があればその値、無ければ GPU 0 の容量。"""
    for key in ("H3FAST_VRAM_GIB", "H3FAST_VRAM_CAP_GIB"):
        v = os.getenv(key, "").strip()
        if v:
            return float(v)
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:   # noqa: BLE001  torch 無し / GPU 無し(gateway モードなど)
        pass
    return None


def budget_for_vram(vram_gib: float | None) -> int:
    """VRAM の大きさに応じた予算。表の「その容量以下で最大の段」を選ぶ(32GB 未満は 32GB の段)。"""
    if vram_gib is None:
        return VRAM_BUDGETS[0][1]
    chosen = VRAM_BUDGETS[0][1]
    for gib, tokens in VRAM_BUDGETS:
        if vram_gib + 0.5 >= gib:   # 31.8GiB の 32GB 級を 32 の段に入れる
            chosen = tokens
    return chosen


def resolve_profile(name: str | None = None) -> Profile:
    """H3FAST_PROFILE(既定 32gb-blackwell)のプロファイルに、環境変数の上書きを当てる:
    H3FAST_LORA_REF(4step / 8step)、予算は VRAM の大きさから(H3FAST_MAX_TOKENS で直接指定も可)。"""
    import dataclasses

    prof = PROFILES[name or os.getenv("H3FAST_PROFILE", "32gb-blackwell")]
    lora_ref = os.getenv("H3FAST_LORA_REF", "").strip()
    if lora_ref:
        if lora_ref not in LORA_REF_FILES:
            raise ValueError(f"H3FAST_LORA_REF は {list(LORA_REF_FILES)} から: {lora_ref}")
        prof = dataclasses.replace(prof, lora_ref=lora_ref)
    mt = os.getenv("H3FAST_MAX_TOKENS", "").strip()
    max_tokens = int(mt) if mt else budget_for_vram(detect_vram_gib())
    return dataclasses.replace(prof, max_tokens=max_tokens)

# 量子化キャッシュ・TE キャッシュの置き場。当面は diffusers-movie-server のものを共用する(配布しない前提、設計 §決めたこと)。
PREQUANT_DIR = Path(os.getenv("H3FAST_PREQUANT_DIR", str(Path.home() / "diffusers-movie-server/backends/minimax-h3/models/prequant")))
TE_CACHE_DIR = PREQUANT_DIR / "te_bnb-4bit_prune1"
REF_CACHE_DIR = PREQUANT_DIR / "transformer_ref_pruned_ck_nvfp4"
BASE_CACHE_DIR = PREQUANT_DIR / "transformer_base_pruned_ck_w4a8"


def apply_env_defaults(profile: Profile) -> None:
    """移植した部品が import 時に読む環境変数の既定を、このプロファイルに合わせて入れる。"""
    defaults = {
        "H3_DECODE_VAE": "sol", "H3_SOL_ENGINE": "fast", "H3_SOL_UINT8": "1", "H3_SOL_PAD_T": str(profile.sol_pad_t),
        "H3_SOL_PREWARM": profile.sol_prewarm, "H3_SOL_MAX_ENGINES": "1", "H3_SOL_REF_OFFLOAD": "1", "H3_SOL_SHARE_WEIGHTS": "1", "H3_SOL_CUDA_GRAPH": "0",
        "H3_NVFP4_KEEP_W4A8_LAYERS": profile.nvfp4_keep_w4a8_layers,
        "H3_LORA_FUSE": "2", "H3_LORA_COMPILE_OOP": "1", "H3_TURBO_LORA_SCALE": str(profile.lora_scale),
        "H3_LAST_PIN_LATENTS": "2", "H3_VIDEO_CRF": "16", "H3_VIDEO_X264_PRESET": "veryfast",
        "H3_TE_STREAM": "1", "H3_PROMPT_EMBEDS_CACHE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


# ---- 画角のプリセット(配信の標準サイズ) ----
# 生成は 32 の倍数の形(gen)。16:9 の 768 / 1280 は 32 の倍数に乗らないので最寄りで作り、書き出し(mux)で配信サイズ(out)に拡縮する
# (差は 2〜4%、見た目に出ない)。4:3 と 1024×576 は配信サイズそのまま。縦はそれぞれの転置(スマホ縦・TikTok = 9:16、3:4)。
# 長さの上限(どの級まで使えるか)は max_tokens から決まる(presets() が計算する)。
@dataclass(frozen=True)
class Preset:
    id: str                 # "16:9-768" のように 比:長辺
    aspect: str             # "16:9" / "4:3" / "9:16" / "3:4"
    long_edge: int          # 配信サイズの長辺
    gen: tuple              # 生成の形 (幅, 高さ)。32 の倍数
    out: tuple              # 配信サイズ (幅, 高さ)。gen と違えば mux で拡縮

    @property
    def scale_vf(self) -> str | None:
        """mux の -vf に足す拡縮フィルタ(配信サイズが生成の形と同じなら None)。"""
        if tuple(self.gen) == tuple(self.out):
            return None
        return f"scale={self.out[0]}:{self.out[1]}:flags=lanczos"


def _presets() -> dict[str, Preset]:
    # 横 16:9 と 4:3 を定義し、縦はそれぞれの転置で作る
    land = {
        "16:9": {640: ((640, 352), (640, 360)), 768: ((768, 448), (768, 432)), 1024: ((1024, 576), (1024, 576)), 1280: ((1280, 704), (1280, 720))},
        "4:3": {640: ((640, 480), (640, 480)), 768: ((768, 576), (768, 576)), 1024: ((1024, 768), (1024, 768)), 1280: ((1280, 960), (1280, 960))},
    }
    flip = {"16:9": "9:16", "4:3": "3:4"}
    out: dict[str, Preset] = {}
    for asp, table in land.items():
        for edge, (gen, dst) in table.items():
            out[f"{asp}-{edge}"] = Preset(f"{asp}-{edge}", asp, edge, gen, dst)
            v = flip[asp]
            out[f"{v}-{edge}"] = Preset(f"{v}-{edge}", v, edge, (gen[1], gen[0]), (dst[1], dst[0]))
    return out


PRESETS: dict[str, Preset] = _presets()


# 画質の段。step は評価回数 +1(ref2va は 8step v1.1 LoRA、t2va / fl2va は fl2v 4step LoRA)。CRF は x264。
# fast = 既定(評価 2 / 4 回、CRF 23)。high = 評価 4 / 6 回、CRF 16(線が締まる。時間は denoise が評価回数に比例)。
# 公式 VAE での復号は未実測(デコード窓のピークが増える)ので段に入れていない。
QUALITY: dict[str, dict] = {
    "fast": {"ref2va_steps": 3, "t2va_steps": 5, "crf": 23},
    "high": {"ref2va_steps": 5, "t2va_steps": 7, "crf": 16},
}


def preset_max_seconds(preset: Preset, profile: Profile) -> float | None:
    """このプリセットで使える最長の級(秒)。予算に入る級が無ければ None(= このプロファイルでは使えない)。"""
    w, h = preset.gen
    best = None
    for sec, t in profile.length_classes:
        if (w // 16) * (h // 16) * t <= profile.max_tokens:
            best = sec
    return best


def presets(profile: Profile) -> list[dict]:
    """GUI / API 向けの一覧。使えないものも載せる(max_seconds=None)。"""
    return [{"id": p.id, "aspect": p.aspect, "long_edge": p.long_edge, "canvas": f"{p.gen[0]}x{p.gen[1]}",
             "out": f"{p.out[0]}x{p.out[1]}", "max_seconds": preset_max_seconds(p, profile)} for p in PRESETS.values()]


def align_num_frames(n: int) -> int:
    while n % 17 != 5:
        n += 1
    return n


def seconds_to_num_frames(seconds: float, profile: Profile) -> int:
    seconds = max(profile.min_seconds, min(profile.max_seconds, seconds))
    return align_num_frames(round(seconds * FPS))


def num_frames_to_latents(n: int) -> int:
    """コマ数(17k+5 に揃えてある)→ 映像潜在の個数(5 潜在 = 17 コマ、端数 5 コマ = 2 潜在)。175 → 52、243 → 72、345 → 102。"""
    return 5 * (n // 17) + 2


def check_shape(width: int, height: int, seconds: float, profile: Profile) -> int:
    """形と長さの検査。戻り値はこのクリップの Sol 固定長 T。幅・高さは 32 の倍数(H3 の制約)、潜在/コマ × T は予算以内。"""
    if width % 32 or height % 32 or width < 256 or height < 256:
        raise ValueError(f"幅・高さは 32 の倍数で 256 以上({width}x{height} は不可)")
    pad_t = profile.pad_t_for(seconds)
    per_frame = (width // 16) * (height // 16)
    tokens = per_frame * pad_t
    if tokens > profile.max_tokens:
        raise ValueError(f"{width}x{height} × {seconds}s は予算を超える(潜在 {tokens} > {profile.max_tokens}。"
                         f"この形は {max_seconds_for(width, height, profile) or '2.3 秒でも不可'} まで。予算は VRAM の大きさで決まる)")
    return pad_t


def max_seconds_for(width: int, height: int, profile: Profile) -> float | None:
    """この形で予算に収まる最長の級の秒数。どの級も入らなければ None。"""
    per_frame = (width // 16) * (height // 16)
    best = None
    for sec, t in profile.length_classes:
        if per_frame * t <= profile.max_tokens:
            best = sec
    return best
