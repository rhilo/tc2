# FLUX.1-dev LoRA Training Pipeline

An automated, GPU-accelerated pipeline that turns a folder of raw portrait photos into a trained FLUX.1-dev LoRA. The pipeline is designed to run on a Thunder Compute Ubuntu instance (e.g. `tnr-0`) with one or more NVIDIA GPUs and CUDA 12.8.

It performs the full lifecycle:

1. Provision the environment (Python venv, CUDA-enabled PyTorch, ai-toolkit checkout).
2. Sanitize and crop raw images in parallel across CPU cores.
3. Generate vision-language captions in parallel across one or more GPUs.
4. Synthesize an ai-toolkit YAML training config.
5. Launch the actual LoRA training run.

> **License notice.** This repository is published under a restrictive
> source-available license (see [`LICENSE.md`](LICENSE.md)). It is provided for
> inspection only. No use, copying, modification, training, or distribution is
> granted without prior written permission.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Project layout](#project-layout)
3. [Target environment](#target-environment)
4. [Quick start (full pipeline)](#quick-start-full-pipeline)
5. [Stage 1 — `setup.sh`](#stage-1--setupsh)
6. [Stage 2 — `preprocess.py`](#stage-2--preprocesspy)
7. [Stage 3 — `caption.py`](#stage-3--captionpy)
8. [Stage 4 — `generate_config.py`](#stage-4--generate_configpy)
9. [Stage 5 — `train.sh`](#stage-5--trainsh)
10. [Configuration reference](#configuration-reference)
11. [Performance and scaling notes](#performance-and-scaling-notes)
12. [Troubleshooting](#troubleshooting)
13. [Operational notes](#operational-notes)

---

## Architecture

```mermaid
flowchart LR
    raw["raw_assets.zip"] --> pre["preprocess.py<br/>CPU multiprocessing"]
    pre --> dataset["dataset/clean_v1<br/>768x1152 JPEGs"]
    dataset --> cap["caption.py<br/>JoyCaption multi-GPU"]
    cap --> captioned["dataset/clean_v1<br/>+ .txt captions"]
    captioned --> cfg["generate_config.py"]
    cfg --> yaml["flux_lora_v1.yaml"]
    yaml --> train["train.sh<br/>(ai-toolkit run.py)"]
    train --> ckpt["training_run_01/<br/>LoRA checkpoints + samples"]
```

| Stage | Script | Where it runs | Parallelism |
|-------|--------|---------------|-------------|
| 1 | `setup.sh` | Local shell on instance | n/a |
| 2 | `preprocess.py` | CPU | `multiprocessing.Pool` (`spawn`), one worker per vCPU by default |
| 3 | `caption.py` | One worker process per CUDA device | Multi-GPU sharding + batched generation |
| 4 | `generate_config.py` | CPU | Single process |
| 5 | `train.sh` (ai-toolkit) | GPU 0 (`cuda:0`) | ai-toolkit handles training internally |

---

## Project layout

```
tc2/
├── setup.sh              # Environment provisioner (venv, torch, ai-toolkit)
├── preprocess.py         # Crop, blur-filter, dedupe (CPU multiprocessing)
├── caption.py            # JoyCaption Alpha Two captioning (multi-GPU)
├── generate_config.py    # ai-toolkit YAML synthesizer
├── train.sh              # Training launcher around ai-toolkit run.py
├── requirements.txt      # Python dependencies
├── README.md             # This document
├── LICENSE.md            # Source-available license
└── readme.html           # Standalone HTML reference (legacy)
```

External, created by `setup.sh`:

```
~/ai-toolkit/             # Cloned from https://github.com/ostris/ai-toolkit
./.venv/                  # Project virtual environment
```

---

## Target environment

| Component | Requirement |
|-----------|-------------|
| OS | Ubuntu 24.04 LTS (Thunder Compute default) |
| Shell | `/bin/bash` (do **not** invoke scripts with `sh`) |
| GPU | One or more NVIDIA CUDA-capable GPUs |
| CUDA driver | Compatible with the CUDA 12.8 PyTorch wheels |
| Python | 3.10+ (3.11 recommended) |
| Disk | At least ~50 GB free for model weights, latents cache, and checkpoints |
| Network | Outbound HTTPS to `github.com`, `pypi.org`, `download.pytorch.org`, and `huggingface.co` |
| Tooling | `git`, `python3-venv`, build essentials (pre-installed on Thunder images) |

> The pipeline is **GPU-only** for stages 3 and 5. Captioning and training will
> fail fast if CUDA is unavailable. This is by design; do not attempt to run
> these stages on a CPU-only machine.

---

## Quick start (full pipeline)

Copy the project to the instance (e.g. `~/flux-lora-pipeline/`), then execute the stages in order:

```bash
# 0. Land on the instance
cd ~/flux-lora-pipeline

# 1. Provision env + ai-toolkit (idempotent; safe to re-run)
bash setup.sh
source .venv/bin/activate

# 2. Clean + crop + dedupe a zip of raw images
python3 preprocess.py \
  --zip /home/ubuntu/raw_assets.zip \
  --output /home/ubuntu/dataset/clean_v1

# 3. Generate captions on all visible GPUs
python3 caption.py \
  --dataset /home/ubuntu/dataset/clean_v1 \
  --trigger "glecca"

# 4. Synthesize the ai-toolkit training config
python3 generate_config.py \
  --dataset /home/ubuntu/dataset/clean_v1 \
  --output /home/ubuntu/training_run_01 \
  --config-out ~/ai-toolkit/config/flux_lora_v1.yaml \
  --trigger "glecca"

# 5. Start training
bash train.sh ~/ai-toolkit/config/flux_lora_v1.yaml
```

Replace `"glecca"` with your subject trigger token throughout. The trigger must match across stages 3 and 4.

---

## Stage 1 — `setup.sh`

Idempotent environment provisioner. Safe to re-run; it updates rather than re-creates.

### What it does

```mermaid
flowchart TD
    A["Re-exec under bash if invoked with sh"] --> B["Create .venv if missing"]
    B --> C["Upgrade pip"]
    C --> D["Install PyTorch from cu128 wheel index"]
    D --> E["Install requirements.txt"]
    E --> F{"ai-toolkit checkout exists?"}
    F -->|yes| G["git pull --ff-only<br/>submodule update"]
    F -->|no| H["git clone ostris/ai-toolkit<br/>submodule update"]
    G --> I["pip install ai-toolkit/requirements.txt"]
    H --> I
    I --> J["Patch ai-toolkit run.py:<br/>HF_HUB_ENABLE_HF_TRANSFER → HF_XET_HIGH_PERFORMANCE"]
```

### Run it

```bash
bash setup.sh
source .venv/bin/activate
```

### Important details

- **Always use `bash setup.sh`** (not `sh setup.sh`). The script auto-re-execs under bash if invoked under `dash`, but you should still invoke it correctly.
- **PyTorch is installed from `https://download.pytorch.org/whl/cu128`** — the CUDA 12.8 wheel index. This index only ships Linux wheels; the script is not intended for macOS hosts.
- **`ai-toolkit` is cloned to `~/ai-toolkit`**, not into the project. `train.sh` references this absolute path.
- **`requirements.txt`** also pins `torch>=2.4.0` and `torchvision>=0.19.0`. Because the CUDA wheels are installed first via the cu128 index, pip detects the constraint as already satisfied and does not downgrade to a CPU build.
- **`HF_XET_HIGH_PERFORMANCE` patch**: ai-toolkit's `run.py` historically set the deprecated `HF_HUB_ENABLE_HF_TRANSFER` env var. The setup script patches that line in place when present, so warning noise is suppressed and downloads use the modern Xet backend.

### Re-running

Re-running `setup.sh` will:

- Reuse the existing `.venv` and `~/ai-toolkit` checkout.
- Re-install or upgrade Python dependencies according to current `requirements.txt`.
- Pull the latest `ai-toolkit` and refresh its submodules.
- Re-apply the `run.py` patch if it has been overwritten by an upstream pull.

---

## Stage 2 — `preprocess.py`

Sanitize, crop, blur-filter, and deduplicate raw portrait photos into the training format expected by FLUX (768×1152, 2:3 portrait, JPEG quality 95).

### What it does

1. Validates inputs and extracts the zip into a temp directory.
2. Spawns a `multiprocessing.Pool` (one process per vCPU by default, `spawn` context for clean state per worker).
3. Each worker:
   - Loads the image with OpenCV.
   - Computes Laplacian variance and rejects blurry images (`< --blur-threshold`).
   - Detects the largest face with a Haar cascade. If found, shifts the crop center down by 15% of the crop height so the head lands in the upper third of the frame.
   - Crops to the 2:3 portrait aspect, resizes to 768×1152 with `INTER_LANCZOS4`.
   - Computes a perceptual hash (`imagehash.phash`) and encodes the JPEG bytes.
4. The parent process collects results in order, runs Hamming-distance dedup against previously accepted hashes, and writes the survivors to disk as `img_00001.jpg`, `img_00002.jpg`, …

> **Dedup runs only in the parent process.** Workers compute hashes; the parent
> decides acceptance. This keeps the dedup set strongly consistent even at high
> parallelism.

### CLI

```bash
python3 preprocess.py \
  --zip /home/ubuntu/raw_assets.zip \
  --output /home/ubuntu/dataset/clean_v1 \
  --blur-threshold 80.0 \
  --hash-threshold 5 \
  --workers 0 \
  --chunksize 8
```

| Flag | Default | Description |
|------|---------|-------------|
| `--zip` | required | Path to a `.zip` archive of source images |
| `--output` | required | Directory for cleaned JPEG output |
| `--blur-threshold` | `80.0` | Minimum Laplacian variance; lower keeps softer images |
| `--hash-threshold` | `5` | Minimum Hamming distance between accepted phashes; lower keeps more near-duplicates |
| `--workers` | `0` (= all vCPUs) | Number of worker processes |
| `--chunksize` | `8` | How many images are dispatched to each worker per batch |

### Supported input formats

`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`. Images that fail to decode are silently skipped (logged in the rejection counts).

### Tuning

- **Too many images rejected as blur:** lower `--blur-threshold` (e.g. `40`).
- **Too many similar shots in the output:** lower `--hash-threshold` (e.g. `3`).
- **Workers getting starved on a large dataset:** raise `--chunksize` to amortize IPC.
- **Memory pressure on small instances:** lower `--workers` (e.g. `--workers 4`).

### Output

Numbered JPEGs in `--output`:

```
clean_v1/
├── img_00001.jpg
├── img_00002.jpg
├── img_00003.jpg
└── ...
```

The script prints a one-line summary on success:

```
Done. Kept 142 images. Rejected blur: 7. Rejected duplicates: 11. Output: /home/ubuntu/dataset/clean_v1
```

---

## Stage 3 — `caption.py`

Generates a descriptive `.txt` caption next to each cleaned image using JoyCaption Alpha Two, optimized for multi-GPU bf16 inference.

### What it does

```mermaid
flowchart LR
    A["List images in --dataset"] --> B["Skip files with existing .txt<br/>(unless --overwrite)"]
    B --> C["Shard pending images<br/>round-robin across active GPUs"]
    C --> D["Spawn one worker process per GPU"]
    D --> E["Each worker:<br/>load model in bf16<br/>build chat-template input_ids<br/>generate captions in batches"]
    E --> F["Parent collects progress + done/error<br/>via mp.Queue"]
    F --> G["Each caption written as<br/>'trigger_word, descriptive prose'"]
```

### CLI

```bash
python3 caption.py \
  --dataset /home/ubuntu/dataset/clean_v1 \
  --trigger "glecca" \
  --batch-size 4 \
  --devices all \
  --max-new-tokens 300
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | required | Directory of cleaned images (`.jpg`/`.jpeg`/`.png`) |
| `--trigger` | required | Token prepended to every caption |
| `--overwrite` | off | Regenerate captions even when a matching `.txt` already exists |
| `--max-new-tokens` | `300` | Maximum tokens generated per image |
| `--batch-size` | `4` | Images processed per GPU `generate()` call |
| `--devices` | `all` | CUDA device indexes, e.g. `0`, `0,1`, or `all` |
| `--model-name` | `fancyfeast/llama-joycaption-alpha-two-hf-llava` | Hugging Face captioning model id |

### Behavior

- **Skip-existing by default.** If `img_00001.txt` exists, the worker skips that image. Pass `--overwrite` to force regeneration.
- **Workload sharding.** Pending images are sharded round-robin across the selected GPUs. Each shard becomes one `multiprocessing` child process that loads its own copy of the model on `cuda:N` and processes its slice in `--batch-size` batches.
- **bf16 inference** with TF32 enabled for matmul speedups on Ampere+.
- **Chat-template construction** carefully expands the `image_token_index` to `image_seq_length` repetitions, matching the JoyCaption Alpha Two upstream convention and avoiding double-`<bos>` issues.
- **Failure handling.** If any worker errors (CUDA OOM, model load failure, etc.), the parent terminates all other workers and surfaces the error. Workers that exit without progress also produce a clean error.

### Output format

For each `img_00001.jpg`, a sibling `img_00001.txt` is written:

```
glecca, A young person stands against a soft cream backdrop wearing a wool
turtleneck. Their hair falls loosely past the shoulders in natural waves. The
lighting is diffuse and warm, suggesting an indoor studio with a single key
light from camera right ...
```

The body of the caption is JoyCaption's output with whitespace normalized. The trigger word is prepended exactly once.

### Tuning batch and devices

- **VRAM headroom matters.** JoyCaption loaded in bf16 needs roughly 16–18 GB per worker. On a 24 GB card, `--batch-size 4` is the sweet spot; on 40 GB+ cards, you can push to `--batch-size 8` or higher.
- **Cold start dominates on small datasets.** Each worker downloads/loads the model independently. For <50 images, set `--devices 0` to avoid duplicate load overhead.
- **OOM during generate:** lower `--batch-size`, then lower `--max-new-tokens`.

### First run

On the first invocation the model is downloaded from Hugging Face (≈ 15 GB). Subsequent runs use the local cache at `~/.cache/huggingface/hub/`.

---

## Stage 4 — `generate_config.py`

Synthesizes the ai-toolkit YAML configuration that drives training. Defaults are tuned for portrait LoRA on 24 GB+ GPUs.

### CLI

```bash
python3 generate_config.py \
  --dataset /home/ubuntu/dataset/clean_v1 \
  --output /home/ubuntu/training_run_01 \
  --config-out ~/ai-toolkit/config/flux_lora_v1.yaml \
  --trigger "glecca" \
  --name flux_lora_v1 \
  --steps 2000
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | required | Cleaned image + caption directory (Stage 2 + 3 output) |
| `--output` | required | ai-toolkit `training_folder` where checkpoints land |
| `--config-out` | required | Destination path for the YAML |
| `--trigger` | required | Trigger word, embedded in config and sample prompts |
| `--model-id` | auto | Override for `model.name_or_path` |
| `--name` | `flux_lora_v1` | ai-toolkit job name |
| `--steps` | `2000` | Total training steps |

### Model reference resolution

`model.name_or_path` is resolved in this order:

1. `--model-id` if explicitly passed.
2. Local diffusers tree at `/home/ubuntu/FLUX.1-dev` or `/home/ubuntu/flux1-dev` (must contain `model_index.json` or `transformer/config.json`).
3. Newest Hugging Face snapshot under `~/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-dev/snapshots/`.
4. Hugging Face repo id `black-forest-labs/FLUX.1-dev` (downloads on first train).

If only a single ComfyUI `flux1-dev.safetensors` file is found at any of these paths:

- `/home/ubuntu/flux1-dev.safetensors`
- `~/ComfyUI/models/unet/flux1-dev.safetensors`
- `~/ComfyUI/models/diffusion_models/flux1-dev.safetensors`
- `~/ComfyUI/models/checkpoints/flux1-dev.safetensors`

the script warns the user. **ai-toolkit cannot train from a single safetensors file** — it requires the full diffusers folder layout.

### Pre-downloading the model

For air-gapped or rate-limited environments:

```bash
hf auth login
hf download black-forest-labs/FLUX.1-dev --local-dir /home/ubuntu/FLUX.1-dev
```

Then re-run `generate_config.py`; it will pick up the local folder automatically.

### Generated configuration shape

The YAML follows the ai-toolkit `sd_trainer` schema with these defaults:

| Block | Setting | Value |
|-------|---------|-------|
| network | `type` | `lora` |
| network | `linear` / `linear_alpha` | `16` / `16` |
| save | `dtype` | `float16` |
| save | `save_every` | `250` |
| save | `max_step_saves_to_keep` | `4` |
| datasets | `resolution` | `[768, 1152]` (portrait bucket) |
| datasets | `caption_ext` | `txt` |
| datasets | `caption_dropout_rate` | `0.05` |
| datasets | `cache_latents_to_disk` | `true` |
| train | `batch_size` | `1` |
| train | `gradient_accumulation_steps` | `1` |
| train | `optimizer` | `adamw8bit` |
| train | `lr` | `1e-4` |
| train | `noise_scheduler` | `flowmatch` |
| train | `dtype` | `bf16` |
| train | `gradient_checkpointing` | `true` |
| train | `ema_config.use_ema` | `true` (`ema_decay` 0.99) |
| model | `is_flux` | `true` |
| model | `quantize` | `true` |
| sample | `sampler` | `flowmatch` |
| sample | `sample_every` | `250` |
| sample | `width` / `height` | `768` / `1152` |
| sample | `guidance_scale` | `4` |
| sample | `sample_steps` | `20` |

You can hand-edit the YAML after generation; running `generate_config.py` again will overwrite it.

---

## Stage 5 — `train.sh`

Thin wrapper around ai-toolkit's `run.py`. It activates the project venv, sets the modern HF download env vars, and execs into ai-toolkit.

### Usage

```bash
bash train.sh ~/ai-toolkit/config/flux_lora_v1.yaml
```

### What it does

```bash
#!/usr/bin/env bash
# Equivalent to:
source .venv/bin/activate
export HF_XET_HIGH_PERFORMANCE=1
unset HF_HUB_ENABLE_HF_TRANSFER
cd ~/ai-toolkit
exec python run.py ~/ai-toolkit/config/flux_lora_v1.yaml
```

### Output

Checkpoints and sample renders land in the `training_folder` you passed to `generate_config.py` — e.g. `/home/ubuntu/training_run_01/flux_lora_v1/`:

```
training_run_01/flux_lora_v1/
├── flux_lora_v1_000000250.safetensors
├── flux_lora_v1_000000500.safetensors
├── ...
├── samples/
│   ├── 1_000000250_0.png
│   └── ...
└── config.yaml
```

The final LoRA is the highest-numbered safetensors file. Use it directly in ComfyUI, diffusers, or any FLUX inference setup.

### Resuming or modifying a run

- Edit the YAML in place to change steps, sample prompts, save cadence, etc. Re-running `bash train.sh` from the same config will append to the existing `training_folder` and resume from the latest step save (ai-toolkit semantics).
- To start fresh, point `--output` to a new directory in Stage 4 or delete the existing `training_folder`.

---

## Configuration reference

### Trigger word

The trigger word is the unique token the LoRA learns to associate with your subject. It is used in:

- `caption.py --trigger "<word>"` — prepended to every caption file.
- `generate_config.py --trigger "<word>"` — embedded in the YAML `trigger_word` field and in sample prompts as `[trigger]`.

**The same trigger must be passed to both stages.** Mismatched triggers will produce a LoRA that does not respond to your intended token at inference time.

Pick something short, non-English, and unlikely to collide with real concepts (e.g. `glecca`, `zztoken`, `qx7p`).

### Resolution buckets

The pipeline currently targets a single portrait bucket: 768×1152. This matches the Stage 2 crop and is hard-coded in `generate_config.py` (`PORTRAIT_RESOLUTIONS = [768, 1152]`). To train on landscape or multiple buckets, edit the generated YAML before calling `train.sh`.

### Quantization

The generated config sets `model.quantize: true`. ai-toolkit will quantize the FLUX transformer to fit within typical 24 GB GPU memory during training. Combined with `gradient_checkpointing: true`, this allows portrait LoRA training on a single H100, A100, or RTX 4090.

---

## Performance and scaling notes

### Stage 2 (preprocess)

- Single-threaded throughput: ~3–5 images/sec for 4K source images on a typical CPU core.
- With 8 workers and SSD storage, expect ~25–35 images/sec sustained.
- I/O can dominate; raise `--chunksize` (16, 32) for cold-cache zip extracts.

### Stage 3 (caption)

| Setup | Approx throughput |
|-------|-------------------|
| 1× RTX 4090 (24 GB), `--batch-size 4` | ~1.5–2 captions/sec |
| 1× A100 80 GB, `--batch-size 8` | ~3–4 captions/sec |
| 2× A100 40 GB, `--devices 0,1`, `--batch-size 4` | ~3–4 captions/sec (near-linear) |

Cold-start (model load) adds ~30–60 seconds per worker on a warm cache, several minutes on first download.

### Stage 5 (train)

| Setup | Approx step time | 2000-step run |
|-------|------------------|---------------|
| 1× RTX 4090, batch 1, bf16, quantize | ~1.6 s/step | ~55 min |
| 1× A100 80 GB | ~1.1 s/step | ~37 min |

EMA and gradient checkpointing add a measurable but acceptable overhead. Sample renders (every 250 steps by default) pause training briefly.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `set: Illegal option -o pipefail` during setup | Invoked with `sh setup.sh` on Ubuntu (dash) | Use `bash setup.sh`; the script auto-re-execs but only if the bash interpreter is reachable on `$PATH` |
| `Error: CUDA is required for JoyCaption inference but no GPU was detected.` | No CUDA devices visible, or CPU-only torch wheel installed | Verify `nvidia-smi` and `python3 -c "import torch; print(torch.cuda.is_available())"`. Re-run `bash setup.sh` to reinstall the cu128 wheels |
| `Caption worker on cuda:N failed: OutOfMemoryError` | `--batch-size` too high for VRAM | Lower `--batch-size`; if persists, lower `--max-new-tokens` |
| `Caption worker failed without an error message: pid X: 137` | Worker OOM-killed by the OS, not the CUDA runtime | Lower `--batch-size` and/or `--devices` count to reduce per-process CPU RAM pressure |
| All images rejected by preprocess | `--blur-threshold` too aggressive or source images are very compressed | Lower `--blur-threshold` (e.g. `30`); inspect the zip contents |
| `flux1-dev.safetensors/transformer not found` during training | `model.name_or_path` points at a single safetensors file | Use the diffusers folder layout. Run `hf download black-forest-labs/FLUX.1-dev --local-dir /home/ubuntu/FLUX.1-dev` then re-run `generate_config.py` |
| `No module named 'dotenv'` from ai-toolkit | ai-toolkit dependencies not installed | Re-run `bash setup.sh`; it runs `pip install -r ~/ai-toolkit/requirements.txt` |
| `HF_HUB_ENABLE_HF_TRANSFER` FutureWarning | Outdated env var still set by some ai-toolkit version | Harmless; `train.sh` already unsets it. To silence, re-run `bash setup.sh` so the `run.py` patch is reapplied |
| Captions appear identical | `--overwrite` was not passed; old `.txt` files retained | Add `--overwrite` to regenerate, or delete the existing `.txt` files |
| `Permission denied` writing to `/home/ubuntu/...` | Running as a non-`ubuntu` user | Run as `ubuntu` (the default on Thunder images) or adjust paths under your `$HOME` |

### Verifying the environment

After `bash setup.sh`, confirm the GPU is visible to PyTorch:

```bash
source .venv/bin/activate
python3 - <<'EOF'
import torch
print("torch:", torch.__version__)
print("cuda build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i} =", torch.cuda.get_device_name(i))
EOF
```

Expected output on `tnr-0`:

```
torch: 2.x.x+cu128
cuda build: 12.8
cuda available: True
device count: 1
  cuda:0 = NVIDIA <model name>
```

---

## Operational notes

- **Idempotent stages.** All four scripts are safe to re-run. `preprocess.py` overwrites its `--output`. `caption.py` skips already-captioned images unless `--overwrite` is passed. `generate_config.py` overwrites the YAML. `train.sh` resumes from the latest checkpoint when pointed at an existing `training_folder`.
- **Disk usage to plan for.** FLUX.1-dev diffusers tree ≈ 24 GB. JoyCaption ≈ 15 GB. Latents cache for a 200-image dataset ≈ 1–3 GB. Each checkpoint ≈ 80–150 MB.
- **Restart safety.** If captioning is interrupted (Ctrl+C, SSH drop), re-running `caption.py` will only process images whose `.txt` files do not yet exist. Training resumes from the latest step save automatically.
- **Repository hygiene.** This repo is intended to be deployed onto an instance and run there. Local development artifacts (`.venv`, `tmp_*`) are gitignored.
- **License compliance.** See [`LICENSE.md`](LICENSE.md). The pipeline is published source-available; using or distributing it requires written permission from the copyright holder.
