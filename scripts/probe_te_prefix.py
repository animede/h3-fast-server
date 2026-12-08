"""TE の参照 prefix 符号化(新しい参照画像ごとに 1 回、実測 14〜16s)の内訳を測る: 視覚塔 / LM、ストリーム有無。
使い方: venv/bin/python scripts/probe_te_prefix.py <参照画像> [stream=1|0]"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

import torch  # noqa: E402

from h3fast import config as C  # noqa: E402

PROF = C.PROFILES["32gb-blackwell"]
C.apply_env_defaults(PROF)
from h3fast import prompt as P, te_stream  # noqa: E402

image = Path(sys.argv[1])
stream = (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"
DEVICE = torch.device("cuda")

from diffusers import ModularPipeline  # noqa: E402
from diffusers.modular_pipelines import PipelineState  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3AudioReference, MiniMaxH3ImageReference  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline as _MMP  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

_MMP.min_duration = property(lambda self, _v=PROF.min_seconds: _v)
pipe = ModularPipeline.from_pretrained(C.MODEL_ID)
pipe.register_to_config(reference_image_short_edge=PROF.ref_short_edge)
pipe.load_components(names=["tokenizer", "processor"])
t0 = time.time()
te = AutoModelForImageTextToText.from_pretrained(str(C.TE_CACHE_DIR), dtype=torch.bfloat16, device_map="cuda")
pipe.text_encoder = te
te_stream._apply_te_diet(te)
if stream:
    te_stream.apply_te_stream(te, window=PROF.te_stream_window, min_free_ram_gb=10.0)
torch.cuda.synchronize()
print(f"TE loaded (stream={stream}) in {time.time() - t0:.1f}s, allocated {torch.cuda.memory_allocated() / 2**30:.2f}GiB", flush=True)

# 視覚塔と LM の forward に時計を巻く
tot = {"visual": 0.0, "lm": 0.0}


def wrap(mod, key):
    orig = mod.forward

    def f(*a, **k):
        torch.cuda.synchronize(); t = time.time()
        r = orig(*a, **k)
        torch.cuda.synchronize(); tot[key] += time.time() - t
        return r

    mod.forward = f


wrap(te.model.visual, "visual")
wrap(te.model.language_model, "lm")

# 無音 2.3s を参照に添える(setup step が音声も要る)
import wave  # noqa: E402

import numpy as np  # noqa: E402

wav = Path("/tmp/claude-1000/probe-silence.wav")
with wave.open(str(wav), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
prompt = "The person speaks."
for i in range(3):
    refs = [MiniMaxH3ImageReference.from_file(str(image)), MiniMaxH3AudioReference.from_file(str(wav))]
    state = PipelineState()
    for k, v in (("prompt", prompt), ("references", refs), ("height", PROF.height), ("width", PROF.width), ("num_frames", 56)):
        state.set(k, v)
    _, state = MiniMaxH3Ref2VASetupStep()(pipe, state)
    P._clear_single_ref_prefix_cache("probe")
    tot["visual"] = tot["lm"] = 0.0
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.no_grad():
        enc = P._encode_ref2va_prompt_prefix_cached(pipe, prompt, state.get("normalized_references"), device=DEVICE, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    print(f"run {i}: total {time.time() - t:.2f}s  visual {tot['visual']:.2f}s  lm {tot['lm']:.2f}s  "
          f"embeds {tuple(enc[0].shape)}  peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)
