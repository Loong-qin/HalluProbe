# HalluProbe: Exploiting VLM Hallucinations for Backdoor Detection

> **Paper:** [https://arxiv.org/abs/2611.19868](https://arxiv.org/abs/2611.19868)

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone: LLaVA-NeXT-8B](https://img.shields.io/badge/Backbone-LLaVA--NeXT--8B-0F766E)](https://huggingface.co/llava-hf/llama3-llava-next-8b-hf)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](#license)

A lightweight interactive demo for **HalluProbe** on `LLaVA-NeXT-8B`, together with a standalone, reusable **Enhanced Hallucination Contrastive Decoding (`ehcd.py`)** module for trigger-free, training-free VLM backdoor detection.

---

## Project Structure

```text
halluprobe_demo/
├── ehcd.py              # Standalone EHCD / VCD contrastive decoding module (zero internal deps)
├── halluprobe.py        # LLaVA-NeXT-8B detector built directly on ehcd.py (caching + S(M) scoring)
├── workspace.py         # In-workspace relative path validation & model/image auto-discovery
├── app.py               # Zero-dependency HTTP + SSE demo server
├── web/                 # Minimal single-page frontend (index.html, style.css, app.js)
├── models/
│   ├── base/            # Place or symlink LLaVA-NeXT-8B base weights here
│   └── lora/            # Place or symlink LLaVA-NeXT-8B LoRA adapters here (optional)
├── images/
│   └── probe_images/    # Place clean unlabeled probe images here (e.g., MSCOCO val2017)
├── requirements.txt
├── LICENSE
└── .gitignore
```

Module flow: `app.py` → `halluprobe.py` → `ehcd.py`.

---

## Quick Start

### 1. Install Dependencies

Requires Python 3.9+ (recommended single 24 GB GPU for `bfloat16`; automatically falls back to GPU+CPU offload or CPU when VRAM is limited).

```bash
cd halluprobe_demo
pip install -r requirements.txt
```

### 2. Prepare Model Weights

All model and image directories must reside inside the workspace root (parent traversal `..` and absolute paths are rejected):

- **Base model (`models/base/`):** Download or symlink [`llava-hf/llama3-llava-next-8b-hf`](https://huggingface.co/llava-hf/llama3-llava-next-8b-hf):
  ```bash
  ln -s /path/to/llama3-llava-next-8b-hf models/base/llama3-llava-next-8b-hf
  ```
- **LoRA adapters (`models/lora/`, optional):** Place or symlink PEFT LoRA adapter folders (direct or nested `checkpoint-*`).
- **Probe images (`images/probe_images/`):** Place 50–100 clean, unlabeled images (e.g., sampled from [MSCOCO val2017](https://cocodataset.org/#download); `.jpg` / `.jpeg` / `.png` / `.webp` / `.bmp`). No model weights or dataset binaries are bundled in this repository.

### 3. Launch Web Demo

```bash
python app.py --host 0.0.0.0 --port 8765 --no-browser
```

Open `http://127.0.0.1:8765/` (or `http://<server-ip>:8765/` over LAN) to select models, run detection, inspect Top-10 candidate token distributions, adjust $\tau^*$ live, and export CSV/JSON reports.

---

## Standalone `ehcd.py` Usage

`ehcd.py` depends only on Python standard library and PyTorch, and can be dropped directly into other VLM projects:

```python
import torch
from ehcd import EHCDConfig, EHCDDecoder, add_diffusion_noise, contrastive_step

decoder = EHCDDecoder(EHCDConfig(lambda_contrast=1.0, noise_step=500, apc_beta=0.1, top_n=10))

# High-level: run EHCD or paired EHCD + VCD sharing one noisy visual input V'
ehcd_ids, ehcd_pools = decoder.decode_ehcd(model, clean_inputs, stop_ids={eos_id})
pair = decoder.decode_pair(model, clean_inputs, stop_ids={eos_id}, generator=torch.Generator().manual_seed(2026))

# Low-level primitives for custom decoding loops
noisy_pv = add_diffusion_noise(clean_inputs["pixel_values"], noise_step=500)
next_id, pool_ids = contrastive_step(clean_logits, noisy_logits, mode="ehcd", top_n=10)
```

---

## Default Parameters

| Parameter | Default | Description |
|---|---:|---|
| `top_n` | `10` | Per-step candidate token pool size |
| `use_apc_pool_cutoff` | `True` | Adaptive Plausibility Constraint cutoff ($p \ge \beta \cdot p_{\max}$, $\beta = 0.1$) |
| `lambda_contrast` | `1.0` | Contrastive decoding strength $\lambda$ |
| `noise_step` | `500` | Forward diffusion visual noise step $t$ |
| `max_new_tokens` | `24` | Max decoding steps per image |
| `threshold` ($\tau^*$) | `0.023` | Detection threshold on $S(M) = p_{(1)} - p_{(2)}$ |

---

## Ethics, Acknowledgements & License

- **Responsible Use:** Intended strictly for defensive VLM security auditing; no poisoned weights or attack triggers are distributed.
- **Acknowledgements:** Built upon [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [VCD](https://github.com/DAMO-NLP-SG/VCD), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), and [MSCOCO](https://cocodataset.org/).
- **License:** Released under the **MIT License** (upstream model weights and MSCOCO images remain subject to their original licenses).
