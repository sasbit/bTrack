# Notes: Diffusion Models + bTrack (NeurIPS framing)

## High-level guidance
- Diffusion models are most impactful **before bTrack** (segmentation/detection) or **after bTrack** (trajectory refinement/uncertainty).
- Using diffusion **inside** the bTrack belief matrix is heavy and risky for a thesis; not recommended for a first publishable project.

## Most publishable (NeurIPS-oriented) directions

### Option A (Most feasible, strong story)
**Diffusion-based segmentation → bTrack**

**Research question:** Does diffusion-based segmentation improve downstream tracking accuracy and lineage recovery compared to strong classical/ML baselines (Cellpose, StarDist, U-Net)?

**Why it’s publishable:**
- Clear pipeline improvement with measurable effect.
- Aligns with “perception → tracking” for physical AI.
- Strong, clean evaluation possible.

**Evaluation ideas:**
- Track accuracy (ID switches, track fragmentation, MOT metrics).
- Lineage correctness (if division events are present).
- Robustness under noise/occlusions.

---

### Option B (More novel)
**bTrack → Diffusion trajectory refinement**

**Research question:** Can diffusion models act as trajectory priors to denoise, fill gaps, and quantify uncertainty in bTrack outputs?

**Why it’s publishable:**
- Novel use of diffusion for physical trajectory consistency.
- Generates uncertainty estimates via sampling.
- Can show improvements in physical plausibility/smoothness metrics.

**Evaluation ideas:**
- Smoothness/acceleration constraints.
- Gap imputation accuracy (hide frames, recover).
- Uncertainty calibration (coverage vs. error).

---

### Option C (Ambitious hybrid)
