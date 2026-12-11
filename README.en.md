# h3-fast-server

[日本語](README.md) (formerly h3-fast-engine; renamed 2026-12-09)

A video generation engine (workflow + API + MCP) built around one idea: keep all of MiniMax-H3 resident at fixed shapes and return a clip in seconds.
MiniMax-H3 stays resident in 32GB of VRAM. Text to video + audio (t2va) at 352×640 for 7.25 s takes about 8 s. Reference image(s) to video (ref2va; one or several images, audio optional — without audio H3 generates the sound too; the prompt is supplied by the caller) takes about 4 s per 7.29 s clip. First/last frame to video (fl2va; either frame alone is fine) at 768×448 for 7.25 s takes about 13 s. For t2va / fl2va beyond 14.37 s the engine chains clips, starting each one from the last frame of the previous clip (up to 120 s in total; `prompts` gives one prompt per clip). Quality is chosen with `quality` = fast (default) / high (roughly twice the evaluations and CRF 16; at 768×448 × 7.25 s ref2va goes 9→14 s, fl2va 13→19 s, same VRAM). 1280×704 is limited to 7.25 s: ref2va fast 22 s / high 41 s, fl2va and t2va fast about 45 s, peak 28.8GB (26.8GiB of PyTorch allocation; it passes with the allocation capped at 30GiB, so it is expected to fit a 32GB card).

Usage note: **use reference images and first frames that have a background.** H3 reads a plain white background as "no background" and invents a scene, so beyond one clip (7.25 s) the composition changes from the second clip on (the same happens with fl2va given only a first frame). For longer white-background videos, give fl2va the last frame as well.
Photographs, objects and landscapes behave the same as anime characters (verified in docs/design.md). Any shape that is a multiple of 32 works (768×448 in 12 s, 1024×576 in 24 s, 1024×768 in 35 s, 1280×704 in 43 s), up to 14.37 s per clip. The shape × length limit follows the VRAM size (32GB: 1280×704 up to 7.25 s; 48GB: 10 s; 64GB: 14.37 s; 80GB and up: 1344×1024 for 14.37 s; table in docs/design.md). Standard delivery sizes (long edge 640 / 768 / 1024 / 1280 / 1344 × 16:9, 4:3 and portrait) are selected through presets (`/api/presets`) and the output is scaled to the delivery size at mux time.

![Demo GUI: t2va at 9:16 1280, two per-clip prompts × 10 s chained, quality high](docs/img/demo-gui.png)

The demo GUI (`run_demo.sh`, `http://127.0.0.1:8795/`). Left: inputs (mode, quality, aspect preset, prompt, length, and the per-mode fields). Right: the result and per-clip timings.

- Status: **started 2026-12-08**. Design notes (Japanese) are in [docs/design.md](docs/design.md).
- First target GPU: 32GB Blackwell (RTX 5090 / RTX PRO). 24GB-class and non-Blackwell GPUs come later.
- Origin: a rewrite, as a dedicated resident engine, of the speed-ups measured in December 2026 in
  [Realtime_Narration_Video](https://github.com/animede/Realtime_Narration_Video) and
  [diffusers-movie-server](https://github.com/animede/diffusers-movie-server)
  (NVFP4, Sol-H3-VAE, first/last-frame pinning, embedding cache, block compile).

## Installation

### Requirements

| Item | Details |
|---|---|
| GPU | Blackwell (sm_120) with 32GB VRAM or more (RTX 5090 / RTX PRO). The Sol fast engine (flash-attn-4 / quack) and the SageAttention wheel are sm_120 only; other GPUs are not supported. Measured on a 96GB card: startup peak 21.2GiB, generation at the 768 class 20–25GiB, generation at 1280×704 26.8GiB (all PyTorch allocation; nvidia-smi shows 3–6GiB more of allocator cache plus about 1GiB outside the allocator, but the cache is released automatically at the limit). Startup, 768 and 1280 all pass with `H3FAST_VRAM_CAP_GIB=30` emulating a 32GB card. Not yet verified on a real 32GB card. On 48GB and larger cards the shape × length limits widen automatically (1344×1024 for 14.37s needs 76.6GB) |
| Driver / CUDA | A driver that runs torch 2.9.0+cu128 (verified on RTX PRO 6000, driver 580, CUDA 12.8 wheels) |
| OS / Python | Linux, Python 3.12 (venv) |
| Host RAM | 64GB or more (about 36GiB stays pinned: TE 13 + transformer_ref 13 + VAE 5 + the Sol reference model). Building the caches the first time needs 45GB free. 128GB recommended |
| Disk | In use: Sol-H3-VAE 6GB, lightx2v LoRA 6.5GB, the small MiniMax-H3 parts, and the three quantized caches 42GB. Only for the first-time cache build: the source weights (MiniMax-H3 text_encoder 66GB, MiniMax-H3-Pruned 38GB, Kijai 12.5GB). Running `all` keeps every source, so about 160GB in total; with `--delete-source` each is removed after its step and the peak is 83GB |
| Tools | ffmpeg / ffprobe (libx264). Optional: AivisSpeech (text-to-speech for ref2va, `TTS_URL` default `http://127.0.0.1:10101`) |

The GPU must be dedicated (no TTS, LLM or desktop rendering on the same card).

### 1. venv and dependencies

```bash
cd h3-fast-server
python3.12 -m venv venv && venv/bin/pip install --upgrade pip
venv/bin/pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install "git+https://github.com/huggingface/diffusers.git@d5baa4fb548294f47dbca49890abd4b291204c60"
venv/bin/pip install <sageattention-2.2.0-cp312-cp312-linux_x86_64.whl>
venv/bin/pip install comfy-kitchen==0.2.37 --no-deps
venv/bin/pip install -r requirements.txt --pre
```

Install diffusers, SageAttention and comfy-kitchen (without its dependencies) first; the versions in `requirements.txt` then only confirm them.

- diffusers is a development build with the modular MiniMax-H3 pipeline, pinned to a commit (`diffusers==0.40.0.dev0` in `requirements.txt` only names that build; it is not on PyPI).
- `--pre` is for Sol's `flash-attn-4` / `quack-kernels` / `nvidia-cutlass-dsl` (beta releases).
- SageAttention 2.2.0 needs a wheel built for sm_120. Use the prebuilt wheel from
  [diffusers-movie-server](https://github.com/animede/diffusers-movie-server) (`backends/minimax-h3/third_party/wheels/`) or build it following its `VENV_REBUILD.md` (`MAX_JOBS=4` to protect host RAM).
  Without it, set `Profile.attn_backend` in `h3fast/config.py` to `"native"` (SDPA; not measured, slower).
- torchao is pinned to 0.17.0 (the quantized caches use its format). Do not move torch to the 2.11 series (torchao / SageAttention break).

### 2. Models (fetched from Hugging Face on first start)

| Source | Used for |
|---|---|
| `MiniMaxAI/MiniMax-H3` | vae / audio_vae / scheduler / tokenizer / processor (the 32B text_encoder is read from the quantized cache, so the original is not loaded) |
| `multimodalart/MiniMax-H3-Pruned` | remote code and config of the transformer (weights come from the quantized cache; the bf16 38GB is only used when building the cache) |
| `Efficient-Large-Model/Sol-H3-VAE` | fast decoder (`code/` and weights) |
| `lightx2v/Minimax-h3-Turbo` | distilled LoRAs (ref2va: 8step v1.0 default, 8step v1.1 and 4step v1.0 selectable; t2va and fl2va: fl2v 4step v1.0; fetched automatically at startup) |

Models and weights are not redistributed by this repository. Run `huggingface-cli login` first if needed.

### 3. Quantized caches (first time only, `scripts/setup_caches.py`)

The engine reads these three from `H3FAST_PREQUANT_DIR` (default `~/diffusers-movie-server/backends/minimax-h3/models/prequant`; point the variable elsewhere if you keep them elsewhere).
If they are missing, startup stops with an error asking you to run setup. The bundled `scripts/setup_caches.py` builds them (diffusers-movie-server is not needed):

```bash
venv/bin/python scripts/setup_caches.py check
```

```bash
H3FAST_PREQUANT_DIR=$PWD/models/prequant venv/bin/python scripts/setup_caches.py all
```

| Directory | Contents | How it is built (by the script) | Needs / time |
|---|---|---|---|
| `te_bnb-4bit_prune1` (17GB) | The MiniMax-H3 text_encoder (Qwen3-VL-32B) quantized to bnb NF4, with the layers above the one H3 reads (layers 51–63 and lm_head) dropped | Loads the `MiniMaxAI/MiniMax-H3` text_encoder (bf16 66GB, downloaded if absent) in 4-bit with a 51-layer config → `save_pretrained` | about 18GB GPU, about 40 s |
| `transformer_ref_pruned_ck_nvfp4` (12.5GB) | The AdaLN-pruned transformer_ref in comfy-kitchen NVFP4 (QKV kept W4A8) | Loads the `multimodalart/MiniMax-H3-Pruned` transformer_ref (bf16 38GB, downloaded if absent) on the CPU and quantizes layer by layer on the GPU | 45GB free host RAM, about 35 s |
| `transformer_base_pruned_ck_w4a8` (12.5GB) | Kijai's W4A8 release converted to this project's format | Converts `minimax_h3_fl2va_pruned_w4a8_mixed.safetensors` from `Kijai/MiniMax-H3-experimental` (12.5GB, downloaded if absent; `--kijai-file` if you already have it) | no GPU, about 2 min including download |

The script uses one GPU exclusively, so stop the demo first. The output matches what diffusers-movie-server produces bit for bit, tensor by tensor (all three verified on 2026-12-09).

Disk: the source weights are not deleted, so running `all` needs the sources (66 + 38 + 12.5GB) plus the outputs (42GB), about 160GB in total. With `--delete-source` each source is removed after its step
(te: only the text_encoder shards, ref: only the bf16 shards of transformer_ref, base: the whole Kijai repository; the config, remote code and other small files the engine reads at startup are kept),
so the peak is the te step's 66 + 17 = 83GB:

```bash
H3FAST_PREQUANT_DIR=$PWD/models/prequant venv/bin/python scripts/setup_caches.py all --delete-source
```

### 4. Start

```bash
H3FAST_PYTHON=$PWD/venv/bin/python bash run_demo.sh
```

The GUI is at `http://127.0.0.1:8795/`; the API is `/api/jobs` on the same port (the docstring in `h3fast/api.py` is the specification). Startup takes 2–3 minutes to load the resident models and warm up Sol for 352×640 / 640×352.
A shape used for the first time costs 40–90 s of Sol autotuning, so prewarm the presets you will use:

```bash
venv/bin/python scripts/prewarm_presets.py --only 16:9-768,9:16-768
```

| Variable | Default | Meaning |
|---|---|---|
| `H3FAST_PYTHON` | the movie-server venv | Python to use |
| `H3FAST_BACKEND` | `native` | `native` = resident engine / `gateway` = through movie-server |
| `H3FAST_PREQUANT_DIR` | movie-server's `models/prequant` | where the quantized caches live |
| `H3FAST_PROFILE` | `32gb-blackwell` | default shape (352×640). `32gb-blackwell-landscape` is 640×352 |
| `H3FAST_LORA_REF` | `8step` | distilled LoRA for ref2va (`4step` / `8step` = 8step v1.0 / `8step-v1.1`; v1.1 can darken anime-style clips mid-way) |
| `HOST` / `PORT` | `127.0.0.1` / `8795` | listen address |
| `TTS_URL` / `TTS_SPEAKER_ID` | `http://127.0.0.1:10101` / `888753760` | AivisSpeech (text-to-speech for ref2va) |
| `CUDA_VISIBLE_DEVICES` | — | pick one GPU on multi-GPU machines |
| `H3FAST_VRAM_CAP_GIB` | — | cap on PyTorch's allocation (GiB), to emulate a smaller GPU on a larger one (e.g. 30 for a 32GB card) |
| `H3FAST_VRAM_GIB` | GPU 0's capacity | VRAM (GiB) the budget is computed from; the shape × length limits follow from it (table in docs/design.md) |
| `H3FAST_MAX_TOKENS` | from VRAM | set the per-clip latent-token limit directly (w/16 × h/16 × T) |
| `H3FAST_AUTOTUNE_CLONES` | `1` | how many cloned input sets quack's autotuner keeps when a new shape is first built. 1 makes the first-build peak equal to steady state; 0 = quack's default (4 sets, +50KB per token) |
| `H3FAST_SHAPES_FILE` | `~/.cache/h3fast/sol_shapes.json` | record of Sol shapes already built on this machine (decides whether the first-build budget applies) |

### 5. Check

```bash
curl -s http://127.0.0.1:8795/api/presets | head -c 300
```

```bash
curl -s -X POST http://127.0.0.1:8795/api/jobs -F mode=t2va -F canvas=640x352 -F seconds=5 --form-string "prompt=A small orange cat walks along a sunlit garden path, birds chirping."
```

With the returned `id`, once `GET /api/jobs/<id>` reports `"status": "done"`, `GET /api/jobs/<id>/video` serves the mp4 (about 7 s for 5 s at 640×352). The output is in `data/<id>/result.mp4`.

## License and credits

The code in this repository is under the Apache License 2.0 (`LICENSE`, `NOTICE`). Copyright YUZUKI (animede). Every source file carries the notice in its header.

**A request for credit**: if you use this engine or a derivative in a product, service, article, paper or similar, we would appreciate a credit where practical, such as
"h3-fast-server by YUZUKI (animede) — https://github.com/animede/h3-fast-server".
This is a voluntary request; it does not restrict or add conditions to the rights granted by the Apache License 2.0 (the same applies to the commercial-use contact request in `NOTICE`).

Models, weights and external libraries are not redistributed here and remain under their own terms (they are fetched on first start and by setup):

| Name | Used for |
|---|---|
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | the model (text_encoder / VAE / audio VAE / scheduler) |
| [multimodalart/MiniMax-H3-Pruned](https://huggingface.co/multimodalart/MiniMax-H3-Pruned) | AdaLN-pruned transformer (remote code and bf16) |
| [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental) | W4A8 quantized weights for the base (t2va / fl2va) transformer |
| [Efficient-Large-Model/Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) | fast decoder |
| [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | distilled LoRAs (4 / 8 step) |
| [diffusers](https://github.com/huggingface/diffusers) (modular MiniMax-H3) | pipeline |
| [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen), [SageAttention](https://github.com/thu-ml/SageAttention), [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), [torchao](https://github.com/pytorch/ao) | quantization kernels and attention |

Much of `h3fast/` is ported from the same author's [diffusers-movie-server](https://github.com/animede/diffusers-movie-server) (Apache-2.0); each file's docstring names its origin.
