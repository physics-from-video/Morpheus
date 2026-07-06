# Morpheus (ICML 2026)

> Morpheus: Evaluating Newtonian Mechanics in Video Generative Models with Real Physical Systems\
> Antonios Tragoudaras\*, Chenyu Zhang\*, Daniil Cherniavskii\*, Antonios Vozikis†, Thijmen Nijdam†, Derck W. E. Prinzhorn, Mark Bodracska, Nicu Sebe, Andrii Zadaianchuk‡, Stratis Gavves‡ \
> ICML 2026

[![Venue](https://img.shields.io/badge/ICML-2026-purple)](https://icml.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-2504.02918-b31b1b.svg)](https://arxiv.org/abs/2504.02918)
[![Website](https://img.shields.io/badge/🌐-Website-blue)](https://physics-from-video.github.io/morpheus-bench/)
[![Dataset on HF](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-md.svg)](https://huggingface.co/datasets/physics-from-video/morpheus-real-world)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **MORPHEUS** :
> A physics-informed benchmark that asks not whether a generated video *looks* real,
> but whether it actually *obeys* the laws of Newtonian physics.

<p align="center">
  <img src="assets/evaluation_comparison.png" alt="Comparison of evaluation methods" width="95%" />
</p>

<p align="center">
  <em><b>Comparison of evaluation methods for video generative models.</b>
  (a) Human or VLM-based judgments provide only qualitative, subjective assessments of
  physical plausibility. (b) Trajectory matching compares generated and ground-truth paths
  but misclassifies physically valid trajectories — e.g. for projectile motion, many
  parabolic paths are valid when the model is conditioned only on an image, since velocity
  cannot be estimated from a single frame. (c) Morpheus evaluates generated videos via
  physics-informed scores, testing both the conservation of physical invariants and
  consistency with the governing equations of motion.</em>
</p>

<p align="center">
  <img src="assets/pipeline.png" alt="Morpheus pipeline overview" width="95%" />
</p>

<p align="center">
  <em><b>Morpheus pipeline.</b></em>
</p>


## Installation

See [INSTALL.md](INSTALL.md). In short (CUDA, MPS, or CPU):

```bash
git clone --recurse-submodules https://github.com/physics-from-video/Morpheus.git
cd Morpheus
bash scripts/install_env.sh          # or: SAM2_BUILD_CUDA=0 bash scripts/install_env.sh  (Mac/CPU)
source .venv/bin/activate
```

## Quickstart: reproduce the real-world scores

```bash
# 1. Download the real-world video split (public dataset, no token required).
morpheus-download-data --local-dir ./data

# 2. Track with SAM2 and score. Defaults to the real-world split and the 9
#    reported phenomenon buckets (non_holonomic is excluded, as in the paper).
morpheus-track-and-score \
    --input-dir ./data --output-dir ./results \
    --methods real-world --calculate-scores
```

> **Note:** the dataset is ~36k small files (per-frame JPGs), which can trip
> Hugging Face's own per-repo rate limit partway through — regardless of
> whether you set a token. `morpheus-download-data` retries automatically,
> waiting ~5 minutes between attempts to match the rate-limit window
> (`--max-retries`/`--retry-wait-seconds`); already-downloaded files are kept,
> so each retry resumes rather than starting over. A full first-time download
> of everything can still take a while across several windows — downloading
> one or a few experiments at a time (`--allow-patterns`) is much faster.

Each video gets a `results/.../combined_scores.json`. Real-world footage is the
benchmark's upper bound: Dynamical Score ~0.96–0.99, Physical Invariance ≥0.90, with no
discarded samples.

## Score a generated model (Wan example)

The same dataset repo also hosts the resized generated-model videos, laid out as
`<conditioning>/<model>/<prompt_type>/<experiment>/<video_dir>/`. Select a model's split
with `--allow-patterns` and score it exactly like the real-world footage:

```bash
# 1. Download just the Wan-2.1 split.
morpheus-download-data --local-dir ./data_wan \
    --allow-patterns "single_frame_conditioning/WAN-2.1/**" "keyframe_interpolation/WAN-2.1/**"

# 2. Track + score (note --methods / --conditioning select the generated tree).
morpheus-track-and-score \
    --input-dir ./data_wan --output-dir ./results_wan \
    --methods WAN-2.1 \
    --conditioning single_frame_conditioning keyframe_interpolation \
    --calculate-scores
```

Narrow the `--allow-patterns` to fetch less (e.g.
`"single_frame_conditioning/WAN-2.1/plain/falling_ball/**"` for a single experiment), or
pass `--allow-patterns all` to download the entire dataset (real-world + every generated
model).

## The two scores

Each video receives two independent physics scores (both in `[0, 1]`, higher is better):

| Paper name | JSON key | What it measures | Module |
|---|---|---|---|
| **Physical Invariance Score** | `physical_score` | conservation of invariants (energy, momentum, period) over a sliding time window | `morpheus/scoring/physical_score.py` |
| **Dynamical Score** | `statistical_score` | fit of a physics-informed neural net to the equation of motion, `1 − min(NMSE, 1)` | `morpheus/scoring/dynamical_score.py` |

> **Note the naming:** the paper's *Dynamical Score* is the code's `statistical_score`,
> and the paper's *Physical Invariance Score* is the code's `physical_score`. The JSON
> keys keep the code names so results diff directly against the paper's score CSVs.

## Pipeline stages

1. **Generate** — run a model on the standardized prompts (reference: [`generation/Wan/`](generation/Wan/README.md)).
2. **Resize** — `morpheus-resize` crops/resizes generated videos to 1280x1024 for fair comparison.
3. **Track** — SAM2 object tracking (`morpheus/tracking/`).
4. **Score** — physics-law scoring (`morpheus/scoring/`).

## Repository layout

```
morpheus/            # the Python package
  device.py            # CUDA/MPS/CPU selection
  taxonomy.py          # experiment/phenomenon/model maps (single source of truth)
  tracking/            # SAM2 tracking + depth + trajectory processing
  scoring/             # physical_score + dynamical_score (PINNs) + combined
  resizing/            # per-model inverse resize to 1280x1024
  data.py              # Hugging Face dataset download
  cli/                 # track_and_score / resize / download_data entry points
scripts/install_env.sh # one installer for CUDA and MPS/CPU
configs/, checkpoints/ # SAM2 config + (downloaded) checkpoint
prompts/               # prompts, reference images, and SAM2 click labels
generation/Wan/        # reference for regenerating model videos
sam2/                  # SAM2 submodule (physics-from-video/sam2_local, pinned to 412c70c)
```

## Citation

```bibtex
@inproceedings{tragoudaras2026evaluating,
  title={Evaluating Newtonian Mechanics in Video Generative Models with Real Physical Systems},
  author={Antonios Tragoudaras and Chenyu Zhang and Daniil Cherniavskii and Antonios Vozikis and Thijmen Nijdam and Derck W. E. Prinzhorn and Mark Bodracska and Nicu Sebe and Andrii Zadaianchuk and Stratis Gavves},
  booktitle={Forty-third International Conference on Machine Learning},
  year={2026},
  url={https://openreview.net/forum?id=f4xAzcMug6}
}
```
