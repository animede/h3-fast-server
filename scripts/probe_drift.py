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
"""全身の参照が顔アップに寄る要因の切り分け(2026-12-09)。公式の ref2va / story-studio では寄らない(ユーザー)。
h3-fast-engine の ref2va が公式と違う点: 先頭・末尾固定、r-n-v 由来のプロンプト、参照の短辺 768(story-studio は 1024、diffusers 既定 2048)、
評価 2 回、vocal_lock、NVFP4。同じ参照(全身・白背景)と音声で条件を 1 つずつ変え、端点画像との相関(drift_metric)で寄りを測る。
使い方: venv/bin/python scripts/probe_drift.py <out_dir> [条件名,...] [--attn native] [--lora-scale 0] [--ref-quant ck-w4a8|int8dyn-convrot]
読み込み時の設定(attention backend、turbo LoRA の強度、ref の量子化キャッシュ)は環境変数とプロファイルの差し替えで変える(別プロセスで)。"""
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("probe")
import argparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out_dir"); ap.add_argument("conds", nargs="?", default="")
ap.add_argument("--attn", default=None); ap.add_argument("--lora-scale", default=None); ap.add_argument("--ref-quant", default=None)
ap.add_argument("--size", default="640x480"); ap.add_argument("--lora-file", default=None); ap.add_argument("--te-patch-linear", default=None)
args = ap.parse_args()
out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
if args.te_patch_linear is not None:
    import os
    os.environ["H3_TE_PATCH_LINEAR"] = args.te_patch_linear
if args.lora_scale is not None:
    import os
    os.environ["H3_TURBO_LORA_SCALE"] = args.lora_scale   # lora.py が import 時に読む(apply_env_defaults は未設定のときだけ入れる)

from h3fast import config as C  # noqa: E402
from h3fast import workflow  # noqa: E402
from h3fast.engine import FastEngine  # noqa: E402

SRC = Path("data/67c7892eede3")
W, H = (int(v) for v in args.size.split("x"))
ref = workflow.crop_to_aspect(SRC / "image.png", out_dir / "reference.png", W, H)
endpoint = Image.open(workflow.cover_crop(SRC / "image.png", out_dir / "endpoint.png", W, H))
audio = SRC / "chunk-000.wav"
# 12-09 までの r-n-v 由来の固定文(workflow から外した。記録の再現用にここへ写す)
_RNV_BASE = ("The person in the reference image speaks naturally to the camera, front-facing or three-quarter view. "
             "The lips, teeth, and jaw move in sync with the supplied speech audio and rest closed in silence. "
             "Preserve the exact identity and appearance of the reference. Keep the head and body nearly still. "
             "Allow only tiny natural blinking and breathing. No hand gestures, nodding, swaying, broad poses, or "
             "exaggerated facial expressions. Stable camera. Keep the exact background, lighting and clothing of the reference "
             "image. ")
_RNV_FULL = ("Full body shot framed exactly like the reference image: the whole body from head to feet stays visible, "
             "the figure keeps the same size and position in the frame as in the reference, the camera does not zoom in, "
             "push in, or crop to the face.")
P_RNV = _RNV_BASE + ("Framed exactly like the reference image: the same crop and the same camera distance as the reference, "
                     "the camera does not zoom in or push in.")
P_NEUTRAL = ("Use the exact same person from the reference image; preserve facial identity, hair, outfit, and visual style unchanged. "
             "The person speaks the supplied audio naturally; the lips and jaw articulate every phoneme in precise synchronization with the "
             "reference audio, and rest closed in silence. Subtle natural breathing. Stable camera, the same framing as the reference image.")
P_FULL = P_NEUTRAL + " Full body shot: the whole body from head to feet stays visible, the figure keeps the same size and position in the frame."
# (名前, 先頭固定, 末尾固定, プロンプト, 短辺, steps, vocal_lock)
COND = {
    "A_base": (True, True, P_RNV, 768, None, True),
    "B_nopin": (False, False, P_RNV, 768, None, True),
    "C_nopin_se1024": (False, False, P_RNV, 1024, None, True),
    "D_nopin_se1024_neutral": (False, False, P_NEUTRAL, 1024, None, True),
    "E_D_steps5": (False, False, P_NEUTRAL, 1024, 5, True),
    "F_D_novocal": (False, False, P_NEUTRAL, 1024, None, False),
    "G_base_se1024": (True, True, P_RNV, 1024, None, True),
    "H_nopin_neutral_se768": (False, False, P_NEUTRAL, 768, None, True),
    "I_nopin_full_se1024": (False, False, P_FULL, 1024, None, True),
    "J_pin_neutral_se1024": (True, True, P_NEUTRAL, 1024, None, True),
    # LoRA 無し(--lora-scale 0)用: 蒸留なしなので評価回数を増やす(9 = 評価 8 回)
    "K_B_steps9": (False, False, P_RNV, 768, 9, True),
    "L_D_steps9": (False, False, P_NEUTRAL, 1024, 9, True),
    "M_I_steps9": (False, False, P_FULL, 1024, 9, True),
    # 8 step 用 LoRA(lightx2v ref2v 8step v1.1)を 3 回評価(steps 4)で: 15.20 の「構図が安定する」側
    # プロンプトの言い回しの切り分け(基準構成 = 4 step 用 LoRA・2 回評価)
    # _PROMPT_BASE のどの文が寄せるか(基準構成)
    "V_neutral_plus_camera": (False, False, P_NEUTRAL + " The person speaks to the camera, front-facing or three-quarter view.", 768, None, True),
    "W_neutral_plus_nolist": (False, False, P_NEUTRAL + " No hand gestures, nodding, swaying, broad poses, or exaggerated facial expressions.", 768, None, True),
    "X_base_minus_nolist": (False, False, _RNV_BASE.replace("No hand gestures, nodding, swaying, broad poses, or exaggerated facial expressions. ", "").strip(), 768, None, True),
    "Y_base_minus_camera": (False, False, _RNV_BASE.replace(" to the camera, front-facing or three-quarter view", "").strip(), 768, None, True),
    # デモ経路との差(8 step 用 LoRA、固定なし、vocal_lock なし): デモの文 + shot=full を短辺 768 / 1024 で、P_FULL を 768 で
    "Z1_demo_full_se768": (False, False, workflow.build_prompt("", "full"), 768, None, False),
    "Z2_demo_full_se1024": (False, False, workflow.build_prompt("", "full"), 1024, None, False),
    "Z3_pfull_se768": (False, False, P_FULL, 768, None, False),
    "Z4_pfull_se1024_novl": (False, False, P_FULL, 1024, None, False),
    "Q_base_only": (False, False, _RNV_BASE.strip(), 768, None, True),
    "R_rnv_nozoom": (False, False, _RNV_BASE + "Framed exactly like the reference image, the same camera distance as the reference.", 768, None, True),
    "T_base_fullframing": (False, False, _RNV_BASE + _RNV_FULL, 768, None, True),
    "U_neutral_lora0_steps9": (False, False, P_NEUTRAL, 768, 9, True),
    "N_B_steps4": (False, False, P_RNV, 768, 4, True),
    "O_D_steps4": (False, False, P_NEUTRAL, 1024, 4, True),
    "P_I_steps4": (False, False, P_FULL, 1024, 4, True),
}
names = args.conds.split(",") if args.conds else list(COND)

def frames_gray(mp4, w=44, h=80):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vf", f"scale={w}:{h}", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))

ref_g = np.asarray(endpoint.convert("L").resize((44, 80))).astype(np.float32)
import dataclasses  # noqa: E402

prof = C.PROFILES["32gb-blackwell"]
if args.lora_file:
    key = next(k for k, (f, _) in C.LORA_REF_FILES.items() if f == args.lora_file)
    prof = dataclasses.replace(prof, lora_ref=key)
if args.attn:
    prof = dataclasses.replace(prof, attn_backend=args.attn)
if args.ref_quant:
    prof = dataclasses.replace(prof, quant=args.ref_quant)
    C.REF_CACHE_DIR = C.PREQUANT_DIR / {"ck-w4a8": "transformer_ref_pruned_ck_w4a8", "int8dyn-convrot": "transformer_ref_pruned_int8convrot"}[args.ref_quant]
log.info("profile: attn=%s quant=%s ref_cache=%s lora_file=%s lora_scale_env=%s te_patch_linear=%s size=%dx%d", prof.attn_backend, prof.quant,
         C.REF_CACHE_DIR, prof.lora_file_ref, __import__("os").environ.get("H3_TURBO_LORA_SCALE"), __import__("os").environ.get("H3_TE_PATCH_LINEAR"), W, H)
eng = FastEngine(prof); eng.load()
res = []
for name in names:
    first, last, prompt, se, steps, vl = COND[name]
    mp4 = out_dir / f"{name}.mp4"
    t = time.time()
    r = eng.generate_ref2va(prompt=prompt, image=ref, audio=audio, seconds=7.25, seed=8, out=mp4, width=W, height=H,
                            first_frame=endpoint if first else None, last_frame=endpoint if last else None, steps=steps,
                            vocal_lock=vl, ref_short_edge=se)
    f = frames_gray(mp4); c = np.array([corr(x, ref_g) for x in f])
    row = {"name": name, "pins": [first, last], "short_edge": se, "steps": steps, "vocal_lock": vl, "prompt": prompt[:40],
           "corr_mean": round(float(c.mean()), 3), "corr_min": round(float(c.min()), 3), "bad_pct": round(float((c < 0.7).mean() * 100), 1),
           "corr_q": [round(float(np.quantile(c, q)), 2) for q in (0.1, 0.5, 0.9)], "total_s": round(r["total_s"], 1), "text_encode_s": r["text_encode_s"]}
    log.info("RESULT %s", json.dumps(row, ensure_ascii=False))
    res.append(row)
    (out_dir / "probe_drift.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", "select='eq(n\\,5)+eq(n\\,60)+eq(n\\,115)+eq(n\\,170)',scale=-1:160,tile=4x1",
                    "-frames:v", "1", "-vsync", "0", str(out_dir / f"{name}.png")])
log.info("DONE")
