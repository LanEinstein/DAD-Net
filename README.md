<div align="center">

# DAD-Net

**Distribution-Aligned Dual-Stream Learning of Macro Expression Priors for Micro Expression Recognition**

Lan Zhang<sup>1,2</sup>, Xiankai Lu<sup>3,4</sup>, Qi Zhang<sup>1,2</sup>, Tianhuan Huang<sup>5</sup>, Lei Chen<sup>2</sup>, and Xianye Ben<sup>1,2,5,&ast;</sup>

<sup>1</sup>Shenzhen Research Institute of Shandong University &nbsp;&middot;&nbsp; <sup>2</sup>School of Information Science and Engineering, Shandong University<br>
<sup>3</sup>School of Software, Shandong University &nbsp;&middot;&nbsp; <sup>4</sup>Quan Cheng Laboratory &nbsp;&middot;&nbsp; <sup>5</sup>Harbin Engineering University

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F.svg)](LICENSE)

[Overview](#overview) &middot; [Results](#main-results) &middot; [Baselines](#baseline-implementations) &middot; [Structure](#repository-structure) &middot; [Installation](#installation) &middot; [Data Preparation](#data-preparation) &middot; [Training](#training) &middot; [Prediction](#prediction) &middot; [Verification](#verification) &middot; [Citation](#citation)

</div>

---

## Overview

**DAD-Net** transfers macro expression priors to micro expression recognition (MER) without assuming pointwise correspondence between heterogeneous teacher and student features. During training, a frozen macro expression teacher and a trainable **MicroFlowNeXt** student receive the same two-channel onset-to-apex optical flow field. At validation-selected representation depths, **Gaussian Sliced-Wasserstein Distance (GSWD)** aligns the means and standard deviations of teacher and student features along shared random unit projections. At inference, the teacher and channel adapters are discarded, leaving a single-stream student.

<p align="center">
  <img src="assets/framework.png" alt="Overview of the DAD-Net architecture" width="100%">
</p>

### Key Components

- **Frozen Macro Teacher & Channel Adapters:** Pretrained on a subject-disjoint macro expression pool and kept frozen in evaluation mode; $1\times 1$ Conv + BatchNorm adapters (or identity when channel widths match) bridge teacher–student widths during training only.
- **Stage-Selective GSWD Alignment:** Aligns projected first- and second-order feature statistics across unordered spatial-batch tokens ($L=100$ shared unit projections) at dataset-specific validation-selected stages rather than imposing fixed all-stage or pointwise constraints.
- **Flow-Native MicroFlowNeXt Backbone:** Combines **Flow-Consistent Spatial Normalization (FC-SN)** (reorienting displacement vectors after affine sampling), **Gradient-Aware Blocks** (explicit central-difference motion gradient magnitude), **Peak-Enhanced Channel Attention (PECA)**, and batch-axis **MicroSelfAttention**.

---

## Main Results

Three-class UF1 scores reported in the manuscript across three random seeds (`14`, `21`, `42`; mean &plusmn; sample standard deviation, `ddof=1`). See [Reproducibility & Implementation Notes](#reproducibility--implementation-notes) for the current release verification scope.

| Setting | 4DME | CASME3 | DFME |
| --- | :---: | :---: | :---: |
| R1: Plain MicroFlowNeXt student | 0.8547 | 0.7759 | 0.5086 |
| R2: + Macro pretraining | 0.8567 | 0.7794 | 0.5103 |
| R3: + Pointwise matching (FitNets) | 0.8583 | 0.7805 | 0.5112 |
| Fixed all-stage GSWD (`TTTT`) | 0.8661 | 0.8103 | 0.5269 |
| **DAD-Net (Selected GSWD)** | **0.8793 &plusmn; 0.0273** | **0.8214 &plusmn; 0.0131** | **0.5549 &plusmn; 0.0253** |
| *Gain over plain student (R4 &minus; R1)* | *+0.0246* | *+0.0455* | *+0.0463* |
| *Relative gain over pointwise matching (R4 vs. R3)* | *+2.45%* | *+5.24%* | *+8.55%* |

---

## Baseline Implementations

The following links point to code released by the authors of methods compared in Table II. The table follows the order of the manuscript.

| Method | Publication | Official implementation |
| --- | --- | --- |
| MDMO | TAFFC 2016 | [Source archive (ZIP)](https://cg.cs.tsinghua.edu.cn/people/~Yongjin/variant_MDMO_code.zip) |
| S-MDMO | TAFFC 2021 | [Source archive (ZIP)](https://cg.cs.tsinghua.edu.cn/people/~Yongjin/source-code-sparse-MDMO.zip) |
| MMNet | IJCAI 2022 | [muse1998/MMNet](https://github.com/muse1998/MMNet) |
| Micron-BERT | CVPR 2023 | [uark-cviu/Micron-BERT](https://github.com/uark-cviu/Micron-BERT) |
| SR (SRMCL) | TAFFC 2024 | [pakchoi-php/SRMCL](https://github.com/pakchoi-php/SRMCL) |
| CausalNet | ICCV 2025 | [tony19980810/CausalNet](https://github.com/tony19980810/CausalNet) |
| FED (FED-PsyAU) | ICCV 2025 | [MELABIPCAS/FED-PsyAU](https://github.com/MELABIPCAS/FED-PsyAU) |
| MOL | TPAMI 2025 | [CYF-cuber/MOL](https://github.com/CYF-cuber/MOL) |
| TSFmicro | PR 2026 | [Cross-Innovation-Lab/TSFmicro](https://github.com/Cross-Innovation-Lab/TSFmicro) |
| CKTL | TAFFC 2026 | [benxianyeteam/macro_micro-main](https://github.com/benxianyeteam/macro_micro-main) |
| D-FACE | ICLR 2026 | [KinopioIsAllIn/D-FACE](https://github.com/KinopioIsAllIn/D-FACE) |
| GAMDSS | TAFFC 2026 | [Cross-Innovation-Lab/GAMDSS](https://github.com/Cross-Innovation-Lab/GAMDSS) |

---

## Repository Structure

```text
dadnet-code/
├── assets/
│   └── framework.png          # Architecture overview figure
├── dadnet/
│   ├── backbone.py            # MicroFlowNeXt (FC-SN, PECA, GradientAwareBlock, MicroSelfAttention)
│   ├── alignment.py           # Closed-form Gaussian Sliced-Wasserstein Distance (GSWD)
│   ├── model.py               # Dual-stream DADNet wrapper, frozen teacher, channel adapters, widths
│   ├── augmentation.py        # Flow-consistent geometric and intensity augmentations
│   ├── preprocessing.py       # dlib 68-point localization, temporal fallback, TV-L1 optical flow
│   ├── protocols.py           # Label mappings, nested LOSO / DFME splits, stage masks, count checks
│   ├── data.py                # Manifest loading, macro-pool subject isolation, FlowDataset
│   ├── engine.py              # Seeding, AdaBelief + warmup/cosine loop, inference, UF1 metric
│   ├── prepare.py             # CLI: raw frame pairs -> 224x224 TV-L1 flow arrays + flows.csv
│   ├── pretrain.py            # CLI: subject-disjoint macro expression teacher pretraining
│   ├── train.py               # CLI: validation-based student selection and held-out evaluation
│   └── predict.py             # CLI: student ensemble inference from saved checkpoints
├── tests/                     # Unit, protocol, end-to-end pipeline, and saved-run replay tests
├── pyproject.toml
└── LICENSE
```

---

## Installation

From the repository root (the directory containing `pyproject.toml`), use a Python 3.10+ environment with a PyTorch and torchvision build matching your CPU or CUDA setup:

```bash
python -m pip install -e '.[prepare,test]'
```

If you start from precomputed optical flow `.npy` arrays, `python -m pip install -e .` installs only the training and inference dependencies.

### External Assets & Datasets

- **Facial landmark model (for raw-frame preparation):** Download `shape_predictor_68_face_landmarks.dat` from the official dlib release ([shape_predictor_68_face_landmarks.dat.bz2](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)) and decompress it locally (e.g., to `assets/shape_predictor_68_face_landmarks.dat`).
- **Expression benchmarks:** Obtain **4DME**, **CASME3**, **DFME**, and **CK+** from their respective official maintainers under their data-use agreements.

---

## Data Preparation

Create one CSV manifest for the target micro expression dataset and another for its candidate macro expression pool. Each row describes one annotated clip. Paths may be absolute or relative to the CSV file. Keep the naturally numbered frames of each clip in their own directory so bidirectional temporal fallback can search neighboring frames.

| Field | Meaning |
| --- | --- |
| `Onset_Path`, `Apex_Path` | Annotated onset and apex frames. For CK+, supply neutral and near-apex frames. |
| `Subject` | Physical subject ID within the source corpus (use one consistent ID across sessions). |
| `Emotion` | Expression label (e.g., `happiness`, `surprise`, `anger`). Three-class inputs also accept `positive` and `negative`. |
| `Source` | Required in the macro CSV: `ck+`, `casme3`, or `4dme`. |
| `Split` | Required for DFME target data: official `train`, `testA`, or `testB`. |
| `Global_Subject` | Optional complete shared identity key across corpora when the same person appears under different corpus IDs. Otherwise IDs are scoped by source. |
| `Modality` | Optional for 4DME: supply the grayscale subset directly, or mark grayscale rows as `gray` / `grayscale`. |

Example 4DME manifest row:

```csv
Onset_Path,Apex_Path,Subject,Emotion,Modality
clips/S08_003_02_2/Frame_000005101.jpg,clips/S08_003_02_2/Frame_000005107.jpg,S08,negative,grayscale
```

Extract dense $224 \times 224$ TV-$L^1$ optical flow arrays:

```bash
python -m dadnet.prepare annotations/4dme.csv assets/shape_predictor_68_face_landmarks.dat flows/4dme
python -m dadnet.prepare annotations/macro.csv assets/shape_predictor_68_face_landmarks.dat flows/macro
```

The extractor detects the largest face with dlib, applies expanded cropping, resizes to $224 \times 224$, and computes dense TV-$L^1$ flow. If localization fails on a frame, it searches nearby frames bidirectionally (preferring the earlier frame on a tie); a clip with no valid face raises an error. Each export directory stores one floating-point `.npy` per clip and a `flows.csv` manifest recording annotated paths, resolved paths (`Used_Onset_Path`, `Used_Apex_Path`), and an exact `Zero_Flow` flag. Extraction writes atomically via a temporary directory, so a failed run can be retried with the same output path.

To start from precomputed flow arrays, supply `File_Path` in place of `Onset_Path` and `Apex_Path`. Both `(H, W, 2)` and `(2, H, W)` float arrays are accepted, with horizontal and vertical pixel displacements in channels 0 and 1.

### Target Populations

Three-class recognition maps `happiness` to **Positive**, retains **Surprise**, and merges the remaining negative categories into **Negative**. Use grayscale 4DME clips with unmixed labels and CASME3 Part A clips after excluding `others`. Legacy 4DME session suffixes (`_1`, `_2`) are automatically canonicalized before splitting, and training validates exact population counts unless `--allow-subset` is passed.

| Target | Clips | Subjects | Negative | Positive | Surprise | Macro Sources |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4DME | 190 | 41 | 127 | 34 | 29 | CK+, CASME3 |
| CASME3 | 354 | 88 | 224 | 36 | 94 | CK+, 4DME |
| DFME | 2,629 | 259 | 1,871 | 311 | 447 | CK+, CASME3, 4DME |

`dadnet.pretrain` filters the macro sources for the chosen target, excludes all subjects present in the target population, and embeds the included sources and subject keys in `teacher.pt` so `dadnet.train` can enforce subject isolation automatically.

---

## Training

Pretrain a target-specific macro teacher, then run validation-guided student selection and evaluation. The example below runs the 4DME protocol; substitute `casme3` or `dfme` and the corresponding manifests/directories for the other benchmarks.

```bash
python -m dadnet.pretrain 4dme flows/macro/flows.csv flows/4dme/flows.csv outputs/teacher-4dme
python -m dadnet.train 4dme flows/4dme/flows.csv outputs/teacher-4dme/teacher.pt outputs/4dme
```

### Evaluation Protocols

- **4DME and CASME3 (Nested LOSO):** Each outer fold holds out one subject. Within each outer fold, the remaining subjects are partitioned into three subject-disjoint inner folds. For each candidate configuration and epoch, inner validation predictions are pooled to compute UF1. The three student checkpoints from the winning configuration and epoch are retained without refitting, their softmax probabilities are averaged with equal weights on the held-out subject, and all outer predictions are pooled into one confusion matrix to compute one UF1 per seed.
- **DFME (Official Split):** Each candidate trains on `train`, validation UF1 on `testA` selects the winning configuration and epoch, and the single retained student evaluates `testB`.
- **Multi-seed Summary:** All protocols default to seeds `14`, `21`, and `42`, writing per-seed UF1, mean UF1, and sample standard deviation (`ddof=1`) to `results.json`.

### Default Hyperparameters

| Setting | Default |
| --- | --- |
| Input & batch size | 2 channels, $224 \times 224$, batch size `32` (train and eval) |
| Optimization | AdaBelief (`lr=3e-5`, `weight_decay=0.05`), `105` epochs, `5` warm-up epochs + cosine decay, label smoothing `0.05` |
| MicroFlowNeXt backbone | 4 stages, depths `[1, 1, 1, 1]`, PECA reduction `16`, FC-SN diagonal offset `1e-6` |
| GSWD alignment | `100` shared unit projections per stage, population std clamped at `1e-8`, mean over active stages |
| Stage selection | All `15` nonempty subsets of Stages 1–4 (`--mask search`) |

> [!TIP]
> **Compute budget note:** The full default grid searches `3` widths (`nano`, `micro`, `base`) &times; `15` stage masks &times; `4` alignment weights (`0.2`, `0.5`, `1`, `1.5`) &times; `2` augmentation policies (`on`, `off`) = **360 configurations per outer fold** (before repeating across 3 seeds). For faster iteration or targeted experiments, narrow `--widths`, `--mask`, `--weights`, `--policies`, or `--seeds` explicitly.

### Quick Diagnostic Check

For a fast end-to-end check on a local subset, pretrain with `--epochs 1` and restrict the student search space:

```bash
python -m dadnet.pretrain 4dme flows/macro/flows.csv flows/4dme/flows.csv outputs/teacher-check --epochs 1
python -m dadnet.train 4dme flows/4dme/flows.csv outputs/teacher-check/teacher.pt outputs/check-4dme \
  --seeds 14 --epochs 1 --widths nano --weights 0.5 --policies off --mask TFFT --allow-subset
```

`TFFT` aligns Stages 1 and 4. `--allow-subset` relaxes full-benchmark population counts while still enforcing at least four subjects for nested LOSO and three disjoint partitions for DFME. All examples default to `--classes 3`; the label loader also supports the archived CASME3 4-/6-class and DFME 4-/7-class mappings.

---

## Prediction

Supply all checkpoint members belonging to the same seed and fold (`student0.pt`–`student2.pt` for a LOSO fold; `student0.pt` for DFME):

```bash
python -m dadnet.predict \
  --students outputs/4dme/seed14/fold000/student*.pt \
  --flows flows/4dme/clip_000000.npy \
  --device cpu
```

The CLI outputs one JSON line per clip containing `path`, `prediction`, and named class `probabilities`.

> [!NOTE]
> `MicroSelfAttention` operates across the mini-batch axis. To reproduce exact benchmark probabilities from `predictions.npz`, pass clips in their stored order with the same `--batch-size`.

### Saved Run Artifacts

| Artifact | Contents |
| --- | --- |
| `results.json` | Run arguments, per-seed UF1, mean UF1, and sample standard deviation |
| `seed*/fold*/selection.json` | Per-candidate validation histories, selected configuration/epoch, and subject splits |
| `seed*/fold*/student*.pt` | Strict-loadable student weights with dataset, width, and ensemble-group metadata |
| `seed*/fold*/predictions.npz` | Ordered held-out paths, ground-truth labels, and ensemble probabilities |

---

## Verification

Run the unit, protocol, and CPU end-to-end integration tests:

```bash
OMP_NUM_THREADS=1 python -m pytest -q
```

*(If your shell environment injects unrelated system pytest plugins such as ROS `launch_testing`, prefix with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.)*

The suite verifies analytic GSWD values and gradients, permutation invariance, FC-SN vector reorientation, flow augmentation geometry, batch-axis attention, teacher freezing and adapter updates, temporal localization recovery, subject isolation, validation selection, and checkpoint prediction replay.

To audit a completed training directory against its saved checkpoints and original manifest (using the same compute device and numerical stack):

```bash
DADNET_VERIFY_RUN=outputs/4dme OMP_NUM_THREADS=1 python -m pytest -q tests/test_saved_run.py
```

This replays every retained student's inner validation split and held-out test predictions, checks ensemble membership and subject isolation, and recomputes pooled UF1 and the multi-seed summary.

---

## Reproducibility & Implementation Notes

- **Code provenance and defaults:** This release combines the archived `MicroFlowNeXt`, `GSWD`, flow preprocessing, and optical flow augmentation modules with a clean training/evaluation driver reconstructed against the submitted manuscript. The default candidate grid (`nano` / `micro` / `base` widths, weights `0.2 / 0.5 / 1 / 1.5`, augmentation `on / off`), `ultralight` teacher width, post-warmup cosine schedule, and label smoothing of `0.05` are implementation defaults. The original winning checkpoints and exact per-fold selections are not bundled in this release.
- **Software verification scope:** Pre-release verification exercised all 41 4DME and 88 CASME3 outer folds (1 epoch per inner model), the full DFME official split (6 epochs), and DFME subset checks covering the 105-epoch schedule and all 15 masks across three seeds. Full three-seed re-execution of every manuscript UF1 table has not yet been re-run end-to-end with this reconstructed driver.
- **Zero-flow clips in CASME3:** In the CASME3 354-clip benchmark population, 29 clips have pixel-identical aligned onset and apex frames, resulting in exactly zero optical flow fields (`Zero_Flow=True` in `flows.csv`). These clips are retained to preserve the official 354-clip evaluation population. No zero-flow clips were observed in 4DME or DFME.
- **Verified environment:** Python 3.12.7, PyTorch 2.6.0 (CUDA 12.4), torchvision 0.21.0, `adabelief-pytorch` 0.2.1, OpenCV 4.10.0, and dlib 19.24.6.

---

## Citation

If you find this code or paper useful in your research, please cite:

```bibtex
@article{zhang2026dadnet,
  title   = {DAD-Net: Distribution-Aligned Dual-Stream Learning of Macro Expression Priors for Micro Expression Recognition},
  author  = {Zhang, Lan and Lu, Xiankai and Zhang, Qi and Huang, Tianhuan and Chen, Lei and Ben, Xianye},
  journal = {IEEE Transactions (Under Review)},
  year    = {2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
