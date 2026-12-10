# Multimodal Transformer-Based Vehicle Trajectory Prediction Under Uncertain Driving Conditions

**CSCE 883: Graduate Machine Learning, Fall 2026, final project**
Department of Computer Science and Engineering, University of South Carolina

## Authors

| Name | Email | Contribution |
|---|---|---|
| Abdulahi Taiwo | ataiwo@email.sc.edu | Data pipeline (TensorFlow-free Waymo conversion), Transformer K=1 and multimodal K=3, shared evaluation and comparative analysis |
| Pallavi Aashadapu | pallavia@email.sc.edu | LSTM model, tuning and training (code and details in [`lstm/`](lstm/)) |

## Overview

Predicts where a vehicle will be over the next **3 seconds (30 positions)** from its last
**1.1 seconds (11 positions)**, using the Waymo Open Motion Dataset v1.3.1. Compares a
constant-velocity baseline, an LSTM, a single-output Transformer (K=1) and a multimodal
Transformer that outputs 3 candidate paths with probabilities (K=3). All learned models are
trained on the same 1,000 training files and scored on the same 12,700 test vehicles.

## Dataset

- **Waymo Open Motion Dataset v1.3.1** (scenario format): https://waymo.com/open/data/motion/
  (free registration and acceptance of the Waymo non-commercial licence required).
- **Files used:** all 1,000 training files; validation files 00000–00004 for model selection
  (12,145 vehicles) and 00005–00009 as the held-out test set (12,700 vehicles).
- The raw data is not included in this repository because of the licence. `fetch_convert.py` and
  `preprocess_womd.py` download and convert it into exactly the samples used here.

## Project structure

```
waymo-trajectory-transformer/
├── preprocess_womd.py     # Waymo scenario file -> small .npz of vehicle samples (no TensorFlow needed)
├── fetch_convert.py       # download Waymo files in batches + convert in parallel (any number, up to all 1000)
├── models.py              # Transformer (K=1 / K=3), losses, constant-velocity baseline
├── train.py               # training + per-epoch validation, saves best checkpoint
├── analyze.py             # tables, maneuver breakdown, bootstrap CIs, 4 figures (--lstm_pred adds the LSTM)
├── lstm/                  # LSTM model, training, evaluation (see lstm/README.md)
├── requirements.txt
├── scripts/
│   ├── setup.sh           # one-time setup on a Linux GPU machine (e.g. Chameleon)
│   └── run_full.sh        # whole pipeline in one command
├── notebooks/
│   └── colab_runner.ipynb # same pipeline for Google Colab
├── tests/
│   └── test_pipeline.py   # self-test, no download or GPU needed
└── results/
    ├── 1000_files/            # Transformer-only results and training logs
    └── 1000_files_all_models/ # FINAL: CV + LSTM + Transformer K=1/K=3 on the same test set
```

## Setup

You need a Google account registered at https://waymo.com/open (license accepted).

**Linux / Chameleon**
```bash
bash scripts/setup.sh                       # Python env, PyTorch, Google Cloud CLI
source ~/.bashrc
gcloud auth login --no-launch-browser       # sign in with the Waymo-registered account
python tests/test_pipeline.py               # should print "All tests passed."
```

**Local (VS Code, any OS) for reading/editing code and running the tests**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python tests/test_pipeline.py
```

**Google Colab**: open `notebooks/colab_runner.ipynb`.

## Run

```bash
tmux new -s waymo                   # keeps running if SSH drops (detach: Ctrl+B then D)
bash scripts/run_full.sh 5 2        # quick test: 5 training files, 2 epochs
bash scripts/run_full.sh 1000 10    # full dataset: 1000 training files, 10 epochs
```

`run_full.sh N EPOCHS` creates `data_N/{train,val,test}` and `runs_N/`. Validation = Waymo
validation files 00000–00004, test = 00005–00009 (Waymo's own testing split hides the
future, so it cannot be scored). Re-running skips files already converted.

Individual steps:
```bash
python fetch_convert.py --split training --start 0 --end 100 --out data_100/train --workers 16
python train.py   --data data_100 --eval_cv                       # constant-velocity baseline
python train.py   --data data_100 --K 1 --epochs 30 --out runs_100
python train.py   --data data_100 --K 3 --epochs 30 --out runs_100
python analyze.py --data data_100 --runs runs_100 --split test
```

## Data preparation (what preprocess_womd.py does)

- Vehicles only, valid at all 41 steps (11 history + 30 future).
- Agent-centred frame: current position = (0, 0), rotated so the car faces +x.
- Input per step: x, y, vx, vy, sin and cos of heading change (11 × 6).
- Target: future x, y (30 × 2), in metres.
- Cars moving < 2 m in 3 s: only 10% kept (same rule in every split).

## Model

Linear embedding (6 → 128) + learned summary token + learned positional embedding →
3 Transformer encoder layers (4 heads, feed-forward 512, dropout 0.1, pre-norm) →
MLP head (128 → 256 → K × 30 × 2) + confidence head (K scores).
K=1: 646,205 parameters. K=3: 677,303 parameters.

Training: AdamW (lr 3e-4, weight decay 1e-4), one-cycle schedule, batch 256,
gradient clipping 1.0, seed 0. Loss: K=1 = ADE; K=3 = best-of-3 ADE + 0.5 × cross-entropy
on which path was best. Best epoch chosen on validation; final scores on test.

## Results (all models trained on all 1,000 training files, test set of 12,700 vehicles)

All learned models were trained on the same 1,000 Waymo training files (about 4.09 million vehicle
samples) on an NVIDIA Quadro RTX 6000 GPU (Chameleon Cloud). Model selection used the validation set
(12,145 vehicles); every number below is on the separate test set, scored once.

| Model | ADE (m) | FDE (m) | minADE@3 (m) | minFDE@3 (m) |
|---|---|---|---|---|
| Constant velocity | 1.414 | 3.849 | — | — |
| LSTM (residual, hidden 256) | **0.610** | **1.732** | — | — |
| Transformer K=1 | 0.650 | 1.830 | — | — |
| Transformer K=3, top-confidence path | 0.683 | 1.917 | — | — |
| Transformer K=3, best of 3 paths | — | — | **0.364** | **0.977** |

**Paired bootstrap (2,000 resamples), 95% confidence intervals**

| Comparison | Mean difference (m) | 95% CI |
|---|---|---|
| ADE: constant velocity − K=1 | 0.763 | [0.743, 0.785] |
| FDE: constant velocity − K=1 | 2.019 | [1.963, 2.073] |
| ADE: constant velocity − LSTM | 0.804 | [0.783, 0.825] |
| FDE: constant velocity − LSTM | 2.116 | [2.060, 2.176] |
| ADE: LSTM − K=1 | −0.040 | [−0.046, −0.035] |
| FDE: LSTM − K=1 | −0.097 | [−0.112, −0.083] |
| ADE: K=1 − K=3 top path | −0.033 | [−0.038, −0.028] |
| FDE: K=1 − K=3 top path | −0.087 | [−0.101, −0.073] |

- Both learned single-path models cut the constant-velocity error by more than half.
- The LSTM is slightly but significantly better than the single-path Transformer on average
  (0.040 m ADE, 0.097 m FDE), yet it is better on only 47.6% of vehicles: its advantage comes from
  fewer large errors, mainly on right turns and braking.
- The multimodal Transformer's best-of-3 path (minADE 0.364 m) is about 40% closer than any single
  path, in every maneuver. One path is not enough when the future is uncertain.
- minADE@3 / minFDE@3 is a best-of-3 score and is not directly comparable with single-path ADE/FDE.

**By maneuver (test set, ADE / FDE in metres)**

| Maneuver | n | CV ADE | LSTM ADE | K=1 ADE | K=3 minADE | CV FDE | LSTM FDE | K=1 FDE | K=3 minFDE |
|---|---|---|---|---|---|---|---|---|---|
| Straight | 7,484 | 1.390 | 0.696 | 0.740 | 0.406 | 3.752 | 1.971 | 2.079 | 1.078 |
| Braking | 1,548 | 2.517 | 0.772 | 0.847 | 0.433 | 6.855 | 2.076 | 2.235 | 1.084 |
| Left turn | 583 | 3.313 | 0.935 | 0.954 | 0.698 | 9.241 | 2.792 | 2.808 | 2.057 |
| Right turn | 479 | 2.985 | 1.029 | 1.158 | 0.784 | 8.358 | 3.069 | 3.418 | 2.370 |
| Slow / stationary | 2,606 | 0.113 | 0.116 | 0.115 | 0.048 | 0.306 | 0.362 | 0.362 | 0.125 |

**Training setups (each model uses its own recipe; data and evaluation are identical)**

| | LSTM | Transformer K=1 / K=3 |
|---|---|---|
| Parameters | about 0.88M | 0.65M / 0.68M |
| Optimiser | Adam, lr 1e-3, halved on plateau | AdamW, lr 3e-4, one-cycle, weight decay 1e-4 |
| Batch / epochs | 1,024 / early stopping (best epoch 28 of 34) | 256 / 10, best epoch on validation |
| Inputs | standardised | raw (agent frame) |
| Output | correction added to a constant-velocity path | full path; K=3 adds confidences |
| Loss | ADE | K=1: ADE; K=3: best-of-3 ADE + 0.5 × cross-entropy |

**Figures** (in `results/1000_files_all_models/`)

| | |
|---|---|
| ![Single-path predictions](results/1000_files_all_models/fig1_single_overlays.png) | ![Multimodal predictions](results/1000_files_all_models/fig2_multimodal.png) |
| ![Error by model](results/1000_files_all_models/fig3_error_bars.png) | ![Transformer training curves](results/1000_files_all_models/fig4_loss_curves.png) |

To reproduce the combined analysis (after training both models):
```bash
python analyze.py --data data --runs runs_1000 --split test --lstm_pred lstm/results/final_1000/pred_lstm.npy
```

## Notes

- The LSTM uses the same `data/val` and `data/test` files; its predictions are saved as an array of
  shape (12,700, 30, 2) in alphabetical file order, the same row order `analyze.py` uses.
- Model weights and prediction arrays are not tracked by git (`*.pt`, `*.npy`, `*.npz` are ignored).
- Data use follows the Waymo Dataset License Agreement for Non-Commercial Use.

## Citation

If you use this code, please cite:

> A. Taiwo and P. Aashadapu, "Multimodal Transformer-Based Vehicle Trajectory Prediction Under
> Uncertain Driving Conditions," CSCE 883 Final Project Report, University of South Carolina, 2026.

## Contact

Abdulahi Taiwo (ataiwo@email.sc.edu) · Pallavi Aashadapu (pallavia@email.sc.edu)
