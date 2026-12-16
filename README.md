# S³AM: Adapting Single-Stream SAM for Unified Salient Object Detection

<p align="center">
  <a href="https://arxiv.org/abs/2608.17475"><img src="https://img.shields.io/badge/arXiv-2608.17475-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/Status-Public%20Result%20Preview%20(Under%20Review)-blue.svg" alt="Status">
  <img src="https://img.shields.io/badge/Tasks-RGB%20%7C%20RGB--D%20%7C%20RGB--T%20(Single%20Unified%20Model)-2ea44f.svg" alt="Tasks">
</p>

**Authors:** Ruichao Hou¹, Boyue Xu², Tongwei Ren²'³\*, Dongming Zhou⁴, Gangshan Wu², and Jinde Cao⁵'⁶  
¹ China Pharmaceutical University · ² State Key Laboratory for Novel Software Technology, Nanjing University · ³ Institute for Interdisciplinary Intelligent Pharmacy, China Pharmaceutical University · ⁴ Yunnan University · ⁵ Southeast University · ⁶ Purple Mountain Laboratories  
\* Corresponding author: `rentw@nju.edu.cn`

> **Release Status:** This repository is a **public research preview and evidence package** accompanying our revised manuscript (*arXiv:2608.17475 v2*, currently under peer review). It publishes all final saliency prediction maps from our single jointly trained unified model across **RGB-D, RGB-T, and RGB** benchmarks, machine-readable evaluation tables, high-resolution paper figures, conceptual pseudocode, and SHA-256 artifact commitments. Full training/inference code and model checkpoints are intentionally withheld during peer review and will be released upon acceptance.

---

## News

- **[2026-12]** Updated to **S³AM v2 (Unified SOD)**: replaced separate modality-specific models and RGB-NIR zero-shot preview with a **single jointly trained unified model** handling **RGB, RGB-D, and RGB-T** salient object detection using one shared set of parameters (`2.80%` trainable parameters, `-49.0%` GFLOPs vs. dual-stream SAM). Published **19,800** full-resolution prediction maps across 15 benchmark folders and refreshed SHA-256 commitments.
- **[2026-08]** Initial preprint ([arXiv:2608.17475](https://arxiv.org/abs/2608.17475)) and preview maps released.

---

## Overview

Existing SAM-based multi-modal salient object detection (MSOD) methods typically execute the visual foundation backbone twice in dual-stream pipelines or introduce heavy auxiliary prompt networks, while maintaining separate task-specific checkpoints for RGB, RGB-D, and RGB-T sensing.

**S³AM** adapts a single frozen **SAM 2.1 Hiera** backbone to unify **RGB, RGB-D, and RGB-T** salient object detection within one shared model:

1. **Mixture of Subband Experts (MoSE):** Performs shift-invariant 2D Haar stationary wavelet transform (SWT) and image-conditioned four-expert cross-modal subband fusion *before* positional encoding, avoiding periodic PE interference.
2. **Auxiliary Wavelet Pyramid & Mutual Reliability Adapter (MRA):** A lightweight four-stage wavelet pyramid and supervised auxiliary saliency head (`0.21M` params, `0.92 GFLOPs`, `0.22%` of total FLOPs) guide dense parallel MRAs across all four Hiera stages, dynamically balancing low-frequency semantic and high-frequency structural injection via local cosine consistency, signed energy dominance, high-frequency agreement, and entropy certainty cues.
3. **Hypernetwork-Guided Semantic-Structural Decoder (HSSD):** Combines modality-prompted SAM mask-token hypernetwork semantics with a lightweight `7×7` ConvNeXt structural path, gated auxiliary high-frequency skips, decoupled edge supervision, and half-resolution (`H/2`) boundary refinement.

### Paradigm Comparison (Fig. 1)

<p align="center">
  <img src="assets/paradigm_comparison.png" width="88%" alt="Comparison of SAM adaptation paradigms for multi-modal SOD">
</p>

### Overall Architecture (Fig. 2)

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overall architecture of S3AM">
</p>

---

## Key Highlights & Efficiency (Table VI)

| Model | Total Params (M) | Trainable Params (M) | GFLOPs (`512×512`) | FPS (Single-Image) | RGB-T Mean $S_m$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HyPSAM (TCSVT'26) | 919.31 | 176.23 | 6716.9 | 4.07 | 0.939 |
| SAMSOD-Large (TMM'26) | 231.77 | 11.55 | 833.2 | 5.01 | 0.935 |
| **S³AM-Tiny (Unified)** | **32.47** | **4.93** | **65.1** | **24.75** | 0.933 |
| **S³AM-Base+ (Unified)** | **74.62** | **5.25** | **156.7** | **19.82** | 0.938 |
| **S³AM-Large (Unified)** | **218.96** | **6.12 (2.80%)** | **418.7** | **15.24** | **0.941** |

- **49.0% fewer GFLOPs** than a matched shared-backbone dual-stream SAM 2.1-Large reference (`418.7` vs. `820.7` GFLOPs) and **49.7% fewer** than SAMSOD-Large (`833.2` GFLOPs), with **3.0× faster** single-image inference (`15.24` vs. `5.01` FPS) and lower training peak memory (`14.60` vs. `19.52` GiB).
- **One shared unified model** handles RGB (zero-gated auxiliary path + RGB modality prompt), RGB-D, and RGB-T without task-specific fine-tuning.

### Precision–Recall Curves & Reliability Gate Visualizations

<p align="center">
  <img src="assets/pr_curves_9benchmarks.png" width="96%" alt="Precision-Recall curves across 9 benchmarks">
</p>

<p align="center">
  <img src="assets/reliability_gates.png" width="92%" alt="Reliability calibration and learned gate heatmaps under complementary degradations">
</p>

<details>
<summary><b>Click to view Qualitative Comparisons & Ablation Visualizations (Figs. 4–8)</b></summary>

#### RGB-D Qualitative Comparison (Fig. 4)
<p align="center"><img src="assets/qualitative_rgbd.png" width="92%" alt="RGB-D qualitative comparison"></p>

#### RGB-T Qualitative Comparison (Fig. 5)
<p align="center"><img src="assets/qualitative_rgbt.png" width="92%" alt="RGB-T qualitative comparison"></p>

#### RGB Qualitative Comparison (Fig. 6)
<p align="center"><img src="assets/qualitative_rgb.png" width="92%" alt="RGB qualitative comparison"></p>

#### Component Ablation & Feature t-SNE (Figs. 7–8)
<p align="center"><img src="assets/qualitative_ablation.png" width="88%" alt="Qualitative component ablation"></p>
<p align="center"><img src="assets/tsne_ablation.png" width="88%" alt="t-SNE ablation visualization"></p>

</details>

---

## Repository Contents

```text
SSSAM/
├── README.md
├── NOTICE.md
├── PSEUDOCODE.md                 # Non-executable conceptual pipeline (MoSE, MRA, HSSD, unified loss)
├── RESULTS.md                    # Complete per-dataset metrics matching the published maps
├── ARTIFACT_COMMITMENT.sha256    # Timestamped SHA-256 commitments for private final source & unified checkpoint
├── RESULTS_MANIFEST.sha256       # Verifiable SHA-256 manifest for all 19,800 maps, metrics, and figures
├── assets/                       # High-resolution PNG figures from the paper
├── metrics/
│   ├── RGB-D.csv                 # 8 RGB-D benchmarks (5 Table-I + SIP, DES, LFSD)
│   ├── RGB-T.csv                 # 3 RGB-T benchmarks (VT5000, VT1000, VT821)
│   └── RGB.csv                   # 4 RGB benchmarks (DUTS-TE, ECSSD, PASCAL-S, DUT-OMRON)
└── results/
    ├── RGB-D/                    # 3,444 maps (NJU2K_TEST, NLPR_TEST, DUT-RGBD, SSD, STERE, SIP, DES, LFSD)
    ├── RGB-T/                    # 4,321 maps (VT5000/Test, VT1000, VT821)
    └── RGB/                      # 12,035 maps (DUTS-TE, ECSSD, PASCAL-S, DUT-OMRON)
```

All **19,800 prediction maps** are produced by the **same single unified S³AM-Large checkpoint** (`private/checkpoints/unified_final.pt`), saved as 8-bit grayscale PNGs at original ground-truth resolution while retaining original benchmark filenames. See [RESULTS.md](RESULTS.md) for the full quantitative breakdown.

---

## Integrity Verification

Verify every published prediction map, metric CSV, and figure from the repository root with:

```bash
sha256sum --check RESULTS_MANIFEST.sha256
```

`ARTIFACT_COMMITMENT.sha256` records SHA-256 digests of the private final model source files and unified checkpoint. Because those private artifacts are withheld during peer review, this file serves as a timestamped cryptographic commitment that can be independently verified upon full public release after acceptance.

---

## Citation

If you find S³AM or the published prediction maps useful in your research, please cite:

```bibtex
@article{hou2026s3am,
  title={S$^3$AM: Adapting Single-Stream SAM for Unified Salient Object Detection},
  author={Hou, Ruichao and Xu, Boyue and Ren, Tongwei and Zhou, Dongming and Wu, Gangshan and Cao, Jinde},
  journal={arXiv preprint arXiv:2608.17475},
  year={2026}
}
```

See [NOTICE.md](NOTICE.md) for the usage scope and release status of this research preview.
