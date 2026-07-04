# Generating videos with Wan 2.1 (reference)

This directory is a **reference** for how the benchmark videos were generated, using
Wan 2.1 as the worked example. Each video-generative model in Morpheus has its own
environment and entry point; only Wan is shipped here. The scoring pipeline
(`morpheus-track-and-score`) does not depend on any of this — you only need it if you
want to *re-generate* model videos rather than score existing ones.

Everything here is scheduler-agnostic: no `#SBATCH` directives, no `module load`
lines, no hardcoded paths, and no fixed GPU count. GPU visibility is auto-detected at
run time and the launch scales from 1 to N GPUs automatically (see "Running on a
cluster" below).

## What Wan consumes

Prompts and image/video conditioning come from the repo's `prompts/` tree:

- `prompts/{plain,enhanced}/<experiment>.txt` — the prompt (each file ends with a
  `@@`-delimited list of reference-image/video paths used for conditioning).
- `prompts/reference_images/<experiment>/video_0/<N>_frames_video.mp4` — the
  conditioning frames (I2V uses the first frame; FLF2V / keyframe-interpolation uses
  first+last). `holonomic_pendulum` uses `video_5`.

`generate_custom.py` is the Morpheus-authored entry point (not part of upstream Wan).
It parses an input file of the form `prompt@@path1,path2,...` and dispatches to Wan's
`i2v` (single-frame) or `flf2v` (keyframe-interpolation) task. It has no cluster or
scheduler assumptions — the wrapper scripts below are what varies by environment.

## Layout

```
generation/Wan/
├── generate_custom.py          # entry point, drop this into your Wan2.1 checkout
├── config.json                 # {"size": ..., "checkpoint": <weights subdir name>}
├── installation_wan_bash_script.sh   # install env + download weights
├── run_sample_video.sh         # loop over prompt-type x experiment x seed
└── scripts/
    ├── install_env.sh          # conda env + Wan2.1 deps
    ├── download_weights.sh     # Wan2.1-I2V / Wan2.1-FLF2V / Qwen2.5-VL checkpoints
    └── generate_video.sh       # single-video generation (GPU auto-detect + torchrun)
```

## Steps

1. **Get the upstream model code**: clone the `physics-from-video/Wan2.1` fork
   somewhere, and drop `generate_custom.py` into that checkout (or point
   `WAN_REPO_DIR` at it — see below).
2. **Install + download weights**: `bash installation_wan_bash_script.sh`. Runs
   `scripts/install_env.sh` then `scripts/download_weights.sh`.
3. **Generate**: `bash run_sample_video.sh [--cond_num_frames <N>]` loops prompt types
   x experiments x seeds and calls `scripts/generate_video.sh` per video. Output is
   written under `$OUTPUT_ROOT/<conditioning>/Wan/<experiment>_prompt_<prompt_type>/`.
4. **Resize** the output to 1280x1024 with `morpheus-resize`, then score with
   `morpheus-track-and-score` (see the top-level README).

## Configuration (env vars, all optional with generic defaults)

| Var | Default | Meaning |
|---|---|---|
| `WAN_REPO_DIR` | `./Wan2.1` | Your Wan2.1 checkout (where `generate_custom.py` lives) |
| `WAN_ENV_PREFIX` | `./.env_wan` | Conda env path |
| `WAN_WEIGHTS_DIR` | `./weights` | Parent dir for downloaded checkpoints |
| `HF_CACHE_DIR` | `$WAN_ENV_PREFIX/.cache/huggingface` | HF cache |
| `OUTPUT_ROOT` | `./generated_videos` | Where `run_sample_video.sh` writes output |
| `NUM_GPUS` | auto-detected | Override GPU-count auto-detection |

## Running on a cluster

`scripts/generate_video.sh` auto-detects GPU visibility in this order:
`CUDA_VISIBLE_DEVICES` (if already set) → `SLURM_VISIBLE_DEVICES` →
`SLURM_JOB_GPUS` → `SLURM_GPUS_ON_NODE` → `nvidia-smi` fallback, then launches via
`torchrun --nproc_per_node=$NUM_GPUS`, switching to FSDP + Ulysses sequence
parallelism automatically once `NUM_GPUS > 1`. No cluster-specific configuration is
required for this part.

Three ways to run the driver scripts (`installation_wan_bash_script.sh`,
`run_sample_video.sh`):

- **Bare metal / already on a GPU node or in an interactive shell**: just run them
  directly — no env var needed.
- **You hold an interactive SLURM allocation** (e.g. via `salloc`, or an existing job
  ID from `squeue`) and want each step dispatched onto it:
  `export JOBID=<your_job_id>` before running either script — every step is then
  wrapped in `srun --jobid=$JOBID --overlap`.
- **Batch-queued SLURM**: wrap the driver script in your own `sbatch` job, e.g.
  `sbatch --gres=gpu:2 --wrap="bash run_sample_video.sh"`, adding whatever
  `--partition`/`--account`/`module load` lines your cluster requires — those are
  genuinely cluster-specific and out of scope for this reference.

If your cluster uses environment modules (`module load cuda`, `module load
anaconda`, ...) to put `conda`/`nvcc` on `PATH`, load them yourself before running
`installation_wan_bash_script.sh` — that's the one piece that can't be made generic.
