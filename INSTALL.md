# Installation

Morpheus runs on **CUDA** (cluster), **Apple-silicon MPS** (laptop), and **CPU**. Only
small networks are trained (the scoring PINNs), so a laptop is a first-class target.

## Quick start

```bash
git clone --recurse-submodules https://github.com/physics-from-video/Morpheus.git
cd Morpheus

# CUDA machine (builds the SAM2 CUDA extension):
bash scripts/install_env.sh

# Apple silicon / CPU-only (skips the CUDA extension):
SAM2_BUILD_CUDA=0 bash scripts/install_env.sh

source .venv/bin/activate
morpheus-track-and-score --help
```

`scripts/install_env.sh`:

1. initialises the pinned **SAM2** checkout (the `sam2/` git submodule, a fork that
   builds without CUDA when `SAM2_BUILD_CUDA=0`, pinned to commit `412c70c` — the exact
   SAM2 source used for the reported results),
2. creates a virtual environment (`uv` if available, else `python -m venv`),
3. installs SAM2 and the `morpheus` package,
4. downloads the SAM2.1 checkpoint (~900 MB) into `checkpoints/`.

The one environment serves **tracking, scoring, and resizing** (resizing is pure
OpenCV/CPU).

## Device selection

Device is auto-detected as **CUDA → MPS → CPU**. Override with `--device {cuda,mps,cpu}`
on `morpheus-track-and-score`. On MPS, `PYTORCH_ENABLE_MPS_FALLBACK=1` is set so any op
SAM2/DepthAnything have not implemented on MPS falls back to CPU.

## Data

Download the real-world video split from the Hugging Face Hub. The dataset is
public, so no token is required:

```bash
morpheus-download-data --local-dir ./data
```

Setting `HF_TOKEN` is optional and only helps avoid anonymous-download rate limits:

```bash
export HF_TOKEN=hf_...          # never pass tokens as CLI args in shared shells
morpheus-download-data --local-dir ./data
```

This lays out `./data/real-world-cropped/<experiment>/<video_dir>/` with
`frames_for_tracking/` and `info.json`, ready for scoring.

The dataset is ~36k small files, which can trip Hugging Face's own per-repo
rate limit partway through a download (independent of any token). This is
retried automatically, waiting ~5 minutes between attempts to match the
rate-limit window; already-downloaded files are kept, so a retry resumes
rather than starting over. A full first-time download of everything can take
a while across several windows — pass `--allow-patterns` to fetch one or a
few experiments at a time instead, which is much faster. Tune `--max-workers` (lower = gentler),
`--max-retries`, and `--retry-wait-seconds` if you keep hitting it.

## Video generation (optional)

Only needed to re-generate model videos rather than score existing ones. See
[`generation/Wan/README.md`](generation/Wan/README.md) — each model uses its own,
separate environment (not the tracking/scoring env).
