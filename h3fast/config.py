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
#   8step: 同じ 2 回評価で構図を守る(肯定形のショットサイズに従う)。強度は metadata の alpha/rank。版は v1.0
#          (v1.1 は 6 seed 中 3 でアニメ調のカットが途中から暗くなり、後ろ姿の人に半透明の姿が重なる。story-studio の docs/h3fast-repro-20261211.md)
LORA_REF_FILES = {
    "4step": ("minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", 0.05),     # metadata 0.0625 × 0.8
    "8step": ("minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors", 0.0625),       # v1.0(既定。2026-12-11: v1.1 はアニメ調で暗転、後ろ姿に半透明の重なり)
    "8step-v1.1": ("minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors", 0.0625),  # 比較用に残す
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
    max_tokens_first: int = 3520 * 52   # その形を初めて組むときの予算(resolve_profile が VRAM から入れる)
    vram_timeshare: bool = True         # denoise の間は Sol の作業領域を解放し、decode の間は transformer を退避する(ピーク −4〜12GB、+0.5s)
    ref_short_edge: int = 768
    quant: str = "ck-nvfp4"             # transformer_ref
    base_quant: str = "ck-w4a8"         # transformer(base)。NVFP4 化は bf16 pruned base の取得が要る(段階 B)
    nvfp4_keep_w4a8_layers: str = "attn.to_q,attn.to_k,attn.to_v"
    lora_ref: str = "8step"             # LORA_REF_FILES のキー(2026-12-09: 構図を守る 8step を既定に。12-11: 版を v1.1 → v1.0 に。4step / 8step-v1.1 は H3FAST_LORA_REF)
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


# ---- VRAM の大きさ → 1 クリップの予算(潜在トークン N = 幅/16 × 高さ/16 × Sol の固定長 T)----
# 実測(2026-12-10、docs/design.md「VRAM の大きさに応じた予算」): ピークは denoise ではなく Sol の復号で、
#   定常(その形の実行体が構築済み、transformer は退避済み): 4.8GB + 131KB × N(1344×1024 14.37s = 548k で 76.6GB、式どおり)
#   その形の初回構築(quack の JIT の自動調整が走る)は GEMM の入力の複製を n 組持つぶん増える。既定 n=1(sol.py が quack に
#   かける制限、H3FAST_AUTOTUNE_CLONES)では定常と同じ(1344×768 14.37s: 79.8 → 58.7GB)。quack の素(n=4)なら +50KB × N。
#   denoise: 18.6GB + 47KB × N(常に復号より小さい)
# 数値は PyTorch の確保量(1e9 の GB)。GPU 全体はこれに確保器の外(CUDA コンテキスト・カーネル、約 1GiB)が乗る。
DECODE_BASE_GB, DECODE_PER_TOKEN_GB = 4.8, 0.131e-3
CLONE_PER_TOKEN_GB = 0.0125e-3   # 自動調整の複製 1 組あたり(4 組で +50KB/N の実測から)
VRAM_OVERHEAD_GB = 2.0           # 確保器の外 + 余白
TOKENS_HARD_MAX = 5376 * 102     # 1344×1024 の 14.37s(実測した最大。これより大きい形は未計測)


def autotune_clones() -> int:
    """quack の自動調整が持つ入力の複製の組数(H3FAST_AUTOTUNE_CLONES、既定 1。0 は制限なし = quack の既定 4)。"""
    n = int(os.getenv("H3FAST_AUTOTUNE_CLONES", "1") or 0)
    return n if n > 0 else 4


def first_build_per_token_gb() -> float:
    return DECODE_PER_TOKEN_GB + CLONE_PER_TOKEN_GB * max(0, autotune_clones() - 1)


def usable_gb(vram_gib: float) -> float:
    return vram_gib * (2**30 / 1e9) - VRAM_OVERHEAD_GB


def budget_tokens(vram_gib: float | None, first_build: bool = False) -> int:
    """この VRAM で 1 クリップに使える潜在トークン数。first_build=True はその形を初めて組むときの予算(JIT の一時領域込み)。"""
    if vram_gib is None:
        vram_gib = 31.8
    per = first_build_per_token_gb() if first_build else DECODE_PER_TOKEN_GB
    return max(0, min(TOKENS_HARD_MAX, int((usable_gb(vram_gib) - DECODE_BASE_GB) / per)))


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


def resolve_profile(name: str | None = None) -> Profile:
    """H3FAST_PROFILE(既定 32gb-blackwell)のプロファイルに、環境変数の上書きを当てる:
    H3FAST_LORA_REF(4step / 8step / 8step-v1.1)、予算は VRAM の大きさから(H3FAST_MAX_TOKENS で直接指定も可)。"""
    import dataclasses

    prof = PROFILES[name or os.getenv("H3FAST_PROFILE", "32gb-blackwell")]
    lora_ref = os.getenv("H3FAST_LORA_REF", "").strip()
    if lora_ref:
        if lora_ref not in LORA_REF_FILES:
            raise ValueError(f"H3FAST_LORA_REF は {list(LORA_REF_FILES)} から: {lora_ref}")
        prof = dataclasses.replace(prof, lora_ref=lora_ref)
    mt = os.getenv("H3FAST_MAX_TOKENS", "").strip()
    if mt:
        return dataclasses.replace(prof, max_tokens=int(mt), max_tokens_first=int(mt))
    vram = detect_vram_gib()
    return dataclasses.replace(prof, max_tokens=budget_tokens(vram), max_tokens_first=budget_tokens(vram, first_build=True))

# 量子化キャッシュ・TE キャッシュの置き場。当面は diffusers-movie-server のものを共用する(配布しない前提、設計 §決めたこと)。
# この機械で一度組んだ Sol の形 (T,H,W) の記録。quack の JIT キャッシュ(~/.quack/cache)と対で「初回構築」かどうかの判定に使う
SHAPES_FILE = Path(os.getenv("H3FAST_SHAPES_FILE", str(Path.home() / ".cache/h3fast/sol_shapes.json")))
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
# 生成は 32 の倍数の形(gen)。16:9 の 768 / 1280 / 1344 と 4:3 の 1344 は 32 の倍数に乗らないので最寄りで作り、書き出し(mux)で配信サイズ(out)に拡縮する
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
        "16:9": {640: ((640, 352), (640, 360)), 768: ((768, 448), (768, 432)), 1024: ((1024, 576), (1024, 576)), 1280: ((1280, 704), (1280, 720)),
                 1344: ((1344, 768), (1344, 756))},
        "4:3": {640: ((640, 480), (640, 480)), 768: ((768, 576), (768, 576)), 1024: ((1024, 768), (1024, 768)), 1280: ((1280, 960), (1280, 960)),
                1344: ((1344, 1024), (1344, 1008))},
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


# ref2va の参照画像の短辺(/api/jobs の ref_short_edge)に渡せる範囲。大きいほど顔が参照に似るが、参照のトークンが増える
# (check_shape の予算は参照のトークンを数えない)。実測したのは 768(既定)と 1024 だけ
REF_SHORT_EDGE_MIN, REF_SHORT_EDGE_MAX = 256, 2048


def preset_max_seconds(preset: Preset, profile: Profile, known_shapes: frozenset = frozenset()) -> float | None:
    """このプリセットで使える最長の級(秒)。予算に入る級が無ければ None(= このプロファイルでは使えない)。"""
    w, h = preset.gen
    return max_seconds_for(w, h, profile, known_shapes)


def shape_key(width: int, height: int, pad_t: int) -> tuple[int, int, int]:
    """Sol の実行体の鍵 (T, H, W)(潜在の寸法)。"""
    return (pad_t, height // 16, width // 16)


def tokens_budget(profile: Profile, width: int, height: int, pad_t: int, known_shapes: frozenset) -> int:
    """この形に適用する予算。構築済み(known)なら定常、初めてなら初回構築の予算。"""
    return profile.max_tokens if shape_key(width, height, pad_t) in known_shapes else profile.max_tokens_first


class _AllKnown(frozenset):
    """「全部構築済み」として扱う番兵(max_seconds_prepared の計算用)。"""
    def __contains__(self, item) -> bool:
        return True


_ALL_KNOWN = _AllKnown()


def presets(profile: Profile, known_shapes: frozenset = frozenset()) -> list[dict]:
    """GUI / API 向けの一覧。使えないものも載せる(max_seconds=None)。max_seconds は今の状態(初めての形は初回構築の予算)、
    max_seconds_prepared はその形を一度組んだ後(定常の予算)の値。"""
    return [{"id": p.id, "aspect": p.aspect, "long_edge": p.long_edge, "canvas": f"{p.gen[0]}x{p.gen[1]}",
             "out": f"{p.out[0]}x{p.out[1]}", "max_seconds": preset_max_seconds(p, profile, known_shapes),
             "max_seconds_prepared": preset_max_seconds(p, profile, _ALL_KNOWN)} for p in PRESETS.values()]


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


def check_shape(width: int, height: int, seconds: float, profile: Profile, known_shapes: frozenset = frozenset()) -> int:
    """形と長さの検査。戻り値はこのクリップの Sol 固定長 T。幅・高さは 32 の倍数(H3 の制約)、潜在/コマ × T は予算以内。
    予算は VRAM の大きさから(定常)。その形 (T,H,W) を初めて組むときは quack の JIT の一時領域ぶん厳しい予算(初回構築)を使う。"""
    if width % 32 or height % 32 or width < 256 or height < 256:
        raise ValueError(f"幅・高さは 32 の倍数で 256 以上({width}x{height} は不可)")
    pad_t = profile.pad_t_for(seconds)
    per_frame = (width // 16) * (height // 16)
    tokens = per_frame * pad_t
    known = shape_key(width, height, pad_t) in known_shapes
    budget = profile.max_tokens if known else profile.max_tokens_first
    if tokens > budget:
        if not known and tokens <= profile.max_tokens:
            hint = ("この形は定常なら入るが、初回構築(quack の JIT)の一時領域ぶんが足りない。"
                    "大きい GPU で一度 /api/prepare を通して ~/.quack/cache と sol_shapes.json を持ってくれば使える")
        else:
            hint = f"この形は {max_seconds_for(width, height, profile, known_shapes) or '2.3 秒でも不可'} まで。予算は VRAM の大きさで決まる"
        raise ValueError(f"{width}x{height} × {seconds}s は予算を超える(潜在 {tokens} > {budget}。{hint})")
    return pad_t


def max_seconds_for(width: int, height: int, profile: Profile, known_shapes: frozenset = frozenset()) -> float | None:
    """この形で予算に収まる最長の級の秒数。どの級も入らなければ None。"""
    per_frame = (width // 16) * (height // 16)
    best = None
    for sec, t in profile.length_classes:
        if per_frame * t <= tokens_budget(profile, width, height, t, known_shapes):
            best = sec
    return best
