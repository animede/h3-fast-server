"""h3-fast-engine の固定プロファイル。部品モジュール(sol / lora / quant / prompt)は移植元の名残で環境変数を読むので、
それらを import する前にここで既定値を入れる(ユーザーの環境変数があればそちらが勝つ)。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "MiniMaxAI/MiniMax-H3"
PRUNED_REPO = "multimodalart/MiniMax-H3-Pruned"
LORA_REPO = "lightx2v/Minimax-h3-Turbo"
LORA_FILE_REF = "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors"
LORA_FILE_BASE = "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"   # t2va / fl2va 用(t2v 専用の蒸留 LoRA は無い)
FPS = 24
VIDEO_SHIFT_REF = 12.0    # ref2v 768p LoRA は配布既定のまま
VIDEO_SHIFT_BASE = 6.0    # fl2v 768p LoRA は映像 shift 6 で蒸留されている(movie-server の H3_TURBO_VIDEO_SHIFT_BASE と同じ規則)


@dataclass(frozen=True)
class Profile:
    name: str
    width: int                          # 既定の形(起動時の Sol 暖機と warmup)
    height: int
    shapes: tuple = ((352, 640), (640, 352))   # 受け付ける形。Sol の実行体は 1 つだけ常駐し、形が変わると作り直す(~2s)
    steps: int = 3                      # ref2va: 評価 2 回(4 step 用 LoRA、強度 0.8)
    t2va_steps: int = 5                 # t2va / fl2va: 評価 4 回(fl2v 4 step LoRA の設計値。3 回は破綻が出る)
    max_seconds: float = 7.25           # Sol の固定長 52 潜在(7.29s)の内側
    min_seconds: float = 2.3            # 56 コマ
    sol_pad_t: int = 52
    ref_short_edge: int = 768
    quant: str = "ck-nvfp4"             # transformer_ref
    base_quant: str = "ck-w4a8"         # transformer(base)。NVFP4 化は bf16 pruned base の取得が要る(段階 B)
    nvfp4_keep_w4a8_layers: str = "attn.to_q,attn.to_k,attn.to_v"
    lora_scale: float = 0.05            # metadata の 0.0625 × 0.8
    attn_backend: str = "sage"
    video_vf: str | None = None         # 既定はフィルタ無し(hqdn3d はトーキングヘッド向けの任意指定)
    te_stream_window: int = 2

    @property
    def sol_prewarm(self) -> str:
        return f"{self.sol_pad_t}x{self.height // 16}x{self.width // 16}"


PROFILES = {
    "32gb-blackwell": Profile("32gb-blackwell", 352, 640),
    "32gb-blackwell-landscape": Profile("32gb-blackwell-landscape", 640, 352),
}

# 量子化キャッシュ・TE キャッシュの置き場。当面は diffusers-movie-server のものを共用する(配布しない前提、設計 §決めたこと)。
PREQUANT_DIR = Path(os.getenv("H3FAST_PREQUANT_DIR", str(Path.home() / "diffusers-movie-server/backends/minimax-h3/models/prequant")))
TE_CACHE_DIR = PREQUANT_DIR / "te_bnb-4bit_prune1"
REF_CACHE_DIR = PREQUANT_DIR / "transformer_ref_pruned_ck_nvfp4"
BASE_CACHE_DIR = PREQUANT_DIR / "transformer_base_pruned_ck_w4a8"


def apply_env_defaults(profile: Profile) -> None:
    """移植した部品が import 時に読む環境変数の既定を、このプロファイルに合わせて入れる。"""
    defaults = {
        "H3_DECODE_VAE": "sol", "H3_SOL_ENGINE": "fast", "H3_SOL_UINT8": "1", "H3_SOL_PAD_T": str(profile.sol_pad_t),
        "H3_SOL_PREWARM": profile.sol_prewarm, "H3_SOL_MAX_ENGINES": "1", "H3_SOL_REF_OFFLOAD": "1", "H3_SOL_CUDA_GRAPH": "0",
        "H3_NVFP4_KEEP_W4A8_LAYERS": profile.nvfp4_keep_w4a8_layers,
        "H3_LORA_FUSE": "2", "H3_LORA_COMPILE_OOP": "1", "H3_TURBO_LORA_SCALE": str(profile.lora_scale),
        "H3_LAST_PIN_LATENTS": "2", "H3_VIDEO_CRF": "16", "H3_VIDEO_X264_PRESET": "veryfast",
        "H3_TE_STREAM": "1", "H3_PROMPT_EMBEDS_CACHE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


def align_num_frames(n: int) -> int:
    while n % 17 != 5:
        n += 1
    return n


def seconds_to_num_frames(seconds: float, profile: Profile) -> int:
    seconds = max(profile.min_seconds, min(profile.max_seconds, seconds))
    return align_num_frames(round(seconds * FPS))
