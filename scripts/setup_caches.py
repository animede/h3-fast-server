#!/usr/bin/env python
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
"""h3-fast-engine の量子化キャッシュ(初回だけ)を、diffusers-movie-server 無しで作る。

エンジンは起動時に次の 3 つを `H3FAST_PREQUANT_DIR`(既定 ~/diffusers-movie-server/backends/minimax-h3/models/prequant)から読む:

  te_bnb-4bit_prune1/               Qwen3-VL-32B(MiniMax-H3 の text_encoder)を bnb NF4 で量子化し、H3 が読む hidden_states[50]
                                    より上の層(51〜63)と lm_head を落としたもの(transformers の save_pretrained、約 17GB)
  transformer_ref_pruned_ck_nvfp4/  multimodalart/MiniMax-H3-Pruned の transformer_ref(bf16 38GB)を comfy-kitchen NVFP4
                                    (QKV は W4A8 のまま)に量子化したもの(約 12GB)
  transformer_base_pruned_ck_w4a8/  Kijai/MiniMax-H3-experimental の minimax_h3_fl2va_pruned_w4a8_mixed.safetensors(12.5GB)を
                                    本プロジェクトの CKW4A8Linear の state_dict に変換したもの(約 12GB、GPU 不要)

使い方(venv の python で。GPU 1 枚を単独で使う。デモは止めておく):
  venv/bin/python scripts/setup_caches.py check          # 何が有って何が無いか
  venv/bin/python scripts/setup_caches.py all            # 無いものを全部作る
  venv/bin/python scripts/setup_caches.py te|ref|base    # 1 つだけ
  venv/bin/python scripts/setup_caches.py base --kijai-file /path/to/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors
  venv/bin/python scripts/setup_caches.py ref --force    # 有っても作り直す
  venv/bin/python scripts/setup_caches.py all --prequant /somewhere   # 置き場(= H3FAST_PREQUANT_DIR)
  venv/bin/python scripts/setup_caches.py all --delete-source         # 各段の完了後に元の bf16 を HF キャッシュから消す(ディスクのピーク 160GB → 83GB)

要件:
  te   : HF キャッシュに MiniMaxAI/MiniMax-H3 の text_encoder(bf16 14 シャード 66GB。無ければダウンロード)。GPU に約 20GB、ディスク 17GB。
  ref  : multimodalart/MiniMax-H3-Pruned の transformer_ref(bf16 38GB。無ければダウンロード)。空きホスト RAM 45GB 以上(bf16 を CPU に置いて
         層ごとに GPU で量子化)、GPU に数 GB、ディスク 12GB。量子化の設定(QKV を W4A8 に残す)はエンジンのプロファイルと同じ値を使う。
  base : Kijai のファイル(無ければダウンロード 12.5GB)、ディスク 12GB。GPU 不要。

出力は <name>.tmp に書いてから rename する(途中で落ちても壊れたキャッシュが「有効」に見えない)。
ディスク: 元の重みは消さないので、all を通すと元 66 + 38 + 12.5GB と出来上がり 42GB の合計(約 160GB)が要る。--delete-source を付けると
各段の完了後に元を消す(te: text_encoder のシャードだけ、ref: transformer_ref の bf16 シャードだけ、base: Kijai のリポジトリ全体。
config や remote code など、エンジンが起動時に読む小物は残す)ので、ピークは te の段の 66 + 17 = 83GB になる。
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("h3fast.setup")

from h3fast import config as C  # noqa: E402

TE_LAYERS = 51          # H3 は hidden_states[50] を読む → layers[0:51] だけ残す(movie-server の H3_TE_PRUNE=1 と同じ)
KIJAI_REPO = "Kijai/MiniMax-H3-experimental"
KIJAI_FILE = "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors"


# ---------------------------------------------------------------- 共通
def _size_gb(d: Path) -> float:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9 if d.exists() else 0.0


def _exists(d: Path) -> bool:
    return (d / "config.json").exists()


def _free_disk_gb(d: Path) -> float:
    probe = d
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1e9


def _free_ram_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 1e9


def _need_disk(d: Path, gb: float) -> None:
    free = _free_disk_gb(d)
    if free < gb:
        raise SystemExit(f"ディスクの空きが足りません: {free:.1f}GB < {gb}GB({d})")


def _tmp_for(d: Path) -> Path:
    tmp = d.with_name(d.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    return tmp


def _commit(tmp: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    logger.info("saved: %s (%.2fGB)", dst, _size_gb(dst))


def _delete_hf_files(snapshot_dir: Path, patterns: list[str]) -> float:
    """HF キャッシュの snapshot 内で patterns に合うファイルを、symlink 先の blob ごと消す。戻り値は消した GB。
    snapshot 以下の symlink と blobs の両方を消すのは、symlink だけ消しても blob(実体)が残るため。"""
    freed = 0
    for pat in patterns:
        for f in sorted(snapshot_dir.glob(pat)):
            if not (f.is_file() or f.is_symlink()):
                continue
            target = f.resolve() if f.is_symlink() else f
            if target.exists():
                freed += target.stat().st_size
                target.unlink()
            if f.is_symlink():
                f.unlink()
    logger.info("deleted %.1fGB under %s (%s)", freed / 1e9, snapshot_dir, ", ".join(patterns))
    return freed / 1e9


def _delete_hf_repo(repo_id: str) -> float:
    """HF キャッシュのリポジトリ全体(models--org--name)を消す。戻り値は消した GB。"""
    from huggingface_hub.constants import HF_HUB_CACHE

    d = Path(HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))
    if not d.exists():
        return 0.0
    gb = _size_gb(d)
    shutil.rmtree(d)
    logger.info("deleted %.1fGB: %s", gb, d)
    return gb


# ---------------------------------------------------------------- TE
def build_te(dst: Path, device: str, delete_source: bool = False) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig, Qwen3VLConfig

    _need_disk(dst, 20)
    t0 = time.time()
    cfg = Qwen3VLConfig.from_pretrained(C.MODEL_ID, subfolder="text_encoder")
    cfg.text_config.num_hidden_layers = TE_LAYERS   # 51〜63 層と lm_head は読み込み時点で捨てる(GPU にも CPU にも載らない)
    logger.info("TE: loading %s/text_encoder as bnb NF4 with %d layers (downloads 66GB if not cached) ...", C.MODEL_ID, TE_LAYERS)
    te = AutoModelForImageTextToText.from_pretrained(
        C.MODEL_ID, subfolder="text_encoder", config=cfg, dtype=torch.bfloat16, device_map=device,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
    )
    logger.info("TE: loaded in %.0fs, gpu %.1fGB. saving ...", time.time() - t0, torch.cuda.memory_allocated() / 1e9)
    tmp = _tmp_for(dst)
    te.save_pretrained(str(tmp))
    _commit(tmp, dst)
    del te
    torch.cuda.empty_cache()
    if delete_source:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(C.MODEL_ID, allow_patterns=["text_encoder/config.json"]))   # キャッシュ済みの snapshot の場所を得るだけ
        _delete_hf_files(snap, ["text_encoder/*.safetensors"])   # config / tokenizer などの小物は残す


# ---------------------------------------------------------------- transformer_ref(NVFP4)
def build_ref(dst: Path, device: str, delete_source: bool = False) -> None:
    import torch

    from h3fast import quant

    profile = C.resolve_profile()
    C.apply_env_defaults(profile)   # H3_NVFP4_KEEP_W4A8_LAYERS など、量子化の設定をエンジンと同じにする
    _need_disk(dst, 14)
    free_ram = _free_ram_gb()
    if free_ram < 45:
        raise SystemExit(f"空きホスト RAM が足りません: {free_ram:.1f}GB < 45GB(bf16 38GB を CPU に置いて量子化する)")
    t0 = time.time()
    logger.info("ref: resolving %s transformer_ref (downloads 38GB if not cached) ...", C.PRUNED_REPO)
    snapshot = quant.pruned_snapshot_dir(C.PRUNED_REPO, weights=True)
    logger.info("ref: quantizing to %s (keep W4A8: %s) ...", profile.quant, profile.nvfp4_keep_w4a8_layers)
    tr = quant.load_pruned_ref_fresh(snapshot, torch.device(device), 256, quant=profile.quant)
    tmp = _tmp_for(dst)
    quant.save_pruned_ref_cache(tr, tmp, quant=profile.quant)
    _commit(tmp, dst)
    logger.info("ref: done in %.0fs", time.time() - t0)
    del tr
    torch.cuda.empty_cache()
    if delete_source:
        # bf16 シャードだけ消す。config.json / remote code / adaln_affine / index はエンジンが起動時に読む(weights=False の snapshot)
        _delete_hf_files(snapshot, ["transformer_ref/diffusion_pytorch_model-*.safetensors"])


# ---------------------------------------------------------------- base(Kijai W4A8 → CKW4A8 state_dict)
# diffusers-movie-server backends/minimax-h3/scripts/convert_kijai_w4a8.py(同じ作者、Apache-2.0)の移植。
# 形式対応は同スクリプトの docstring のとおり(融合 QKV の行 3 分割、fc1 の GEGLU 半分入替、adaln の折り込み bias、refiner は bf16)。
QKV_SPLIT = {"to_q": 0, "to_k": 1, "to_v": 2}
QUANT_SUFFIX = {"weight": "qdata", "weight_s_rel": "s_rel", "weight_s_channel": "s_channel", "weight_codebook": "codebook"}
TOP_RENAME = {
    "adaln_t_table": "time_embedder.table",
    "audio_patch_proj.weight": "audio_proj_in.weight", "audio_patch_proj.bias": "audio_proj_in.bias",
    "condition_proj.weight": "context_embedder.weight", "condition_proj.bias": "context_embedder.bias",
    "final_layer.adaln_proj.linear.weight": "norm_out.linear.weight", "final_layer.adaln_proj.linear.bias": "norm_out.folded_bias",
    "final_layer.norm.weight": "norm_out.norm.weight",
    "final_layer.audio_out.weight": "audio_proj_out.weight", "final_layer.audio_out.bias": "audio_proj_out.bias",
    "final_layer.video_out.weight": "proj_out.weight", "final_layer.video_out.bias": "proj_out.bias",
    "video_patch_proj.weight": "proj_in.weight", "video_patch_proj.bias": "proj_in.bias",
}


def convert_kijai(src: Path, dst_tmp: Path, pruned_config_dir: Path) -> int:
    import torch
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}

    def put(key: str, tensor: torch.Tensor) -> None:
        assert key not in out, f"二重書き込み: {key}"
        out[key] = tensor

    with safe_open(str(src), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        scale_keys = {k for k in keys if k.endswith(".weight_scale")}
        for k in keys:
            if k.endswith(".comfy_quant") or k == "rope.inv_freq" or k in scale_keys:
                continue
            t = f.get_tensor(k)
            if f"{k}_scale" in scale_keys:
                raise RuntimeError(f"{k}: int8+weight_scale(ConvRot 回転済み)の refiner は未対応(fl2va 版は bf16 なので通常ここへ来ない)")
            if k in TOP_RENAME:
                nk = TOP_RENAME[k]
                if nk == "norm_out.folded_bias":
                    t = t.to(torch.float32)
                elif nk == "norm_out.linear.weight":
                    t = t.to(torch.bfloat16)
                put(nk, t)
                continue
            parts = k.split(".")
            if parts[0] == "token_refiner":
                if parts[1] == "final_norm":
                    put("token_refiner.final_norm.weight", t)
                    continue
                assert parts[1] == "blocks", k
                idx, rest = parts[2], ".".join(parts[3:])
                base = f"token_refiner.refiner_blocks.{idx}"
                if rest == "attn.qkv_proj.weight":
                    q, kk, v = t.chunk(3, dim=0)
                    for name, chunk in (("to_q", q), ("to_k", kk), ("to_v", v)):
                        put(f"{base}.attn.{name}.weight", chunk.contiguous())
                elif rest == "attn.out_proj.weight":
                    put(f"{base}.attn.to_out.0.weight", t)
                elif rest in ("attn.q_norm.weight", "attn.k_norm.weight"):
                    put(f"{base}.attn.{'norm_q' if 'q_norm' in rest else 'norm_k'}.weight", t)
                elif rest == "mlp.fc1.weight":
                    hh = t.shape[0] // 2
                    put(f"{base}.ff.net.0.proj.weight", torch.cat([t[hh:], t[:hh]], dim=0).contiguous())
                elif rest == "mlp.fc2.weight":
                    put(f"{base}.ff.net.2.weight", t)
                elif rest in ("norm1.weight", "norm2.weight"):
                    put(f"{base}.{rest}", t)
                else:
                    raise RuntimeError(f"未知の refiner キー: {k}")
                continue
            assert parts[0] == "blocks", f"未知のキー: {k}"
            idx = parts[1]
            base = f"transformer_blocks.{idx}"
            rest = ".".join(parts[2:])
            if rest.startswith("adaln_proj.linear."):
                if rest.endswith(".weight"):
                    put(f"{base}.adaln_proj.linear.weight", t.to(torch.bfloat16))
                else:
                    put(f"{base}.adaln_proj.folded_bias", t.to(torch.float32))
                continue
            if rest in ("norm1.weight", "norm2.weight"):
                put(f"{base}.{rest}", t)
                continue
            if rest in ("attn.q_norm.weight", "attn.k_norm.weight"):
                put(f"{base}.attn.{'norm_q' if 'q_norm' in rest else 'norm_k'}.weight", t)
                continue
            mod, suffix = rest.rsplit(".", 1)
            new_suffix = QUANT_SUFFIX[suffix]
            if mod == "attn.qkv_proj":
                if new_suffix == "codebook":
                    for name in QKV_SPLIT:
                        put(f"{base}.attn.{name}.codebook", t.clone())
                else:
                    chunks = t.chunk(3, dim=0)
                    for name, pos in QKV_SPLIT.items():
                        put(f"{base}.attn.{name}.{new_suffix}", chunks[pos].contiguous())
            elif mod == "attn.out_proj":
                put(f"{base}.attn.to_out.0.{new_suffix}", t)
            elif mod == "mlp.fc1":
                if new_suffix != "codebook":
                    h = t.shape[0] // 2
                    t = torch.cat([t[h:], t[:h]], dim=0).contiguous()
                put(f"{base}.ff.net.0.proj.{new_suffix}", t)
            elif mod == "mlp.fc2":
                put(f"{base}.ff.net.2.{new_suffix}", t)
            else:
                raise RuntimeError(f"未知の量子化モジュール: {k}")
    # LoRA 射影専用バッファ(forward 未使用)。multimodalart の adaln_affine.safetensors の値を載せる
    with safe_open(str(pruned_config_dir / "adaln_affine.safetensors"), framework="pt", device="cpu") as af:
        put("adaln_basis", af.get_tensor("adaln_basis").to(torch.float32))
        put("adaln_mean", af.get_tensor("adaln_mean").to(torch.float32))
    dst_tmp.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(dst_tmp / "pruned_ck_w4a8_state.pt"))
    shutil.copyfile(pruned_config_dir / "config.json", dst_tmp / "config.json")
    return len(out)


def build_base(dst: Path, kijai_file: Path | None, delete_source: bool = False) -> None:
    from huggingface_hub import hf_hub_download

    from h3fast import quant

    _need_disk(dst, 14 + (0 if kijai_file else 13))
    t0 = time.time()
    from_hub = kijai_file is None
    if from_hub:
        logger.info("base: downloading %s/%s (12.5GB) if not cached ...", KIJAI_REPO, KIJAI_FILE)
        kijai_file = Path(hf_hub_download(KIJAI_REPO, KIJAI_FILE))
    cfg_dir = quant.pruned_snapshot_dir(C.PRUNED_REPO, weights=False) / "transformer_ref"   # config.json と adaln_affine だけ(bf16 は要らない)
    tmp = _tmp_for(dst)
    n = convert_kijai(Path(kijai_file), tmp, cfg_dir)
    _commit(tmp, dst)
    logger.info("base: %d tensors converted in %.0fs", n, time.time() - t0)
    if delete_source and from_hub:   # 手元のファイル(--kijai-file)は消さない
        _delete_hf_repo(KIJAI_REPO)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "all", "te", "ref", "base"])
    ap.add_argument("--prequant", default=None, help="キャッシュの置き場(既定: H3FAST_PREQUANT_DIR)")
    ap.add_argument("--kijai-file", default=None, help="base: 手元にある Kijai の safetensors(無ければ HF から取る)")
    ap.add_argument("--device", default="cuda", help="te / ref の量子化に使う GPU")
    ap.add_argument("--force", action="store_true", help="有っても作り直す")
    ap.add_argument("--delete-source", action="store_true",
                    help="各段の完了後に元の bf16 を HF キャッシュから消す(te: text_encoder のシャード、ref: transformer_ref の bf16、base: Kijai)")
    a = ap.parse_args()
    root = Path(a.prequant) if a.prequant else C.PREQUANT_DIR
    targets = {"te": root / C.TE_CACHE_DIR.name, "ref": root / C.REF_CACHE_DIR.name, "base": root / C.BASE_CACHE_DIR.name}

    print(f"prequant dir: {root}")
    for name, d in targets.items():
        print(f"  {name:4s} {'OK ' if _exists(d) else '-- '} {d.name}  {_size_gb(d):.1f}GB")
    if a.what == "check":
        missing = [n for n, d in targets.items() if not _exists(d)]
        print("missing: " + (", ".join(missing) if missing else "none"))
        return
    todo = ["te", "ref", "base"] if a.what == "all" else [a.what]
    for name in todo:
        d = targets[name]
        if _exists(d) and not a.force:
            logger.info("%s: exists, skip (--force で作り直す): %s", name, d)
            continue
        if name == "te":
            build_te(d, a.device, a.delete_source)
        elif name == "ref":
            build_ref(d, a.device, a.delete_source)
        else:
            build_base(d, Path(a.kijai_file) if a.kijai_file else None, a.delete_source)
    print("done")


if __name__ == "__main__":
    main()
