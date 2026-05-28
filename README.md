# Morpheus (ICML 2026)

> Morpheus: Evaluating Newtonian Mechanics in Video Generative Models with Real Physical Systems\
> Antonios Tragoudaras\*, Chenyu Zhang\*, Daniil Cherniavskii\*, Antonios Vozikis†, Thijmen Nijdam†, Derck W. E. Prinzhorn, Mark Bodracska, Nicu Sebe, Andrii Zadaianchuk‡, Stratis Gavves‡ \
> ICML 2026

[![Venue](https://img.shields.io/badge/ICML-2026-purple)](https://icml.cc/)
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


##  Code release ⏳ 
Star/Watch the repository to be notified when our physics-informed evaluation methodology will be released.
