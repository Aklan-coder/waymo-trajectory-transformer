# LSTM and Constant-Velocity Baseline

This folder holds the **LSTM and constant-velocity baseline** for our CSCE 883 (Machine Learning, Prof. Jianjun Hu) project, *Multimodal Transformer-Based Vehicle Trajectory Prediction Under Uncertain Driving Conditions*. The Transformer models, the data conversion script (`fetch_convert.py`) and the main project README are in the parent folder of this repository.

**Task.** Given 1.1 s of a vehicle's past motion (11 steps at 10 Hz), predict where it will be over the next 3 s (30 steps) on the Waymo Open Motion Dataset.

## Results (final: all 1,000 training files, shared test set)

The final LSTM was trained on all 1,000 Waymo training files (4,086,321 samples), the same data as the Transformer. Model selection used the validation set (12,145 vehicles). The test set (12,700 vehicles, the same cars as the Transformer) was scored once. Errors are in meters. Brackets are 95% bootstrap confidence intervals over vehicles.

| Model | ADE | FDE |
| --- | --- | --- |
| Constant velocity | 1.414 [1.391, 1.437] | 3.849 [3.788, 3.911] |
| **LSTM (residual, hidden 256)** | **0.610 [0.599, 0.622]** | **1.732 [1.702, 1.766]** |

ADE is the mean distance error over all 30 future steps. FDE is the distance error at the last step (3 s).

- The LSTM lowers ADE by 0.804 m (95% CI 0.783 to 0.826) and FDE by 2.116 m (95% CI 2.059 to 2.175) compared with constant velocity. It is better than constant velocity on about 67% of vehicles for ADE and 65% for FDE, so it is not better on every car.
- Against the single-path Transformer (K=1: ADE 0.650, FDE 1.830 on the same test cars), the LSTM is lower by 0.040 m in ADE (95% CI 0.035 to 0.046) and 0.097 m in FDE (95% CI 0.083 to 0.112). It is better on only 47.6% of vehicles, so its advantage comes from fewer large errors, mainly on right turns and braking. Both models were trained with their own recipe, and only the LSTM was tuned (see Limitations).
- The constant-velocity baseline reproduces the Transformer analysis exactly (1.414 / 3.849), which confirms that both models are scored on identical data.

The full four-model comparison, including the multi-path Transformer, is in [`../results/1000_files_all_models/`](../results/1000_files_all_models/). Results and figures for the LSTM: [`results/final_1000/`](results/final_1000/). Training history, config and loss curve: [`results/final_1000/training/`](results/final_1000/training/).

### Results by maneuver (test set, ADE in meters)

| Maneuver | Vehicles | Constant velocity | LSTM | Transformer K=1 |
| --- | --- | --- | --- | --- |
| Straight | 7,484 | 1.390 | 0.696 | 0.740 |
| Braking | 1,548 | 2.517 | 0.772 | 0.847 |
| Left turn | 583 | 3.313 | 0.935 | 0.954 |
| Right turn | 479 | 2.985 | 1.029 | 1.158 |
| Slow / stationary | 2,606 | 0.113 | 0.116 | 0.115 |

Turns and braking are the hardest cases, and the LSTM cuts the constant-velocity error by about a factor of three there. For slow or stationary vehicles, constant velocity is as good as the learned models (it is slightly better in FDE: 0.306 m against 0.362 m). Maneuver labels are computed from the true future, for analysis only.

### Training run (1,000 files)

The best checkpoint was saved at epoch 28 (validation ADE 0.615 m, FDE 1.738 m), and early stopping ended the run at epoch 34. Training and validation ADE stayed within 0.002 m of each other, so there is no sign of overfitting. The run took about 22 minutes on one NVIDIA RTX 6000.

### Tuning (validation set, earlier runs)

Settings were chosen on smaller subsets before the final run. The first six rows use an earlier rebuilt validation set (12,190 vehicles), so they are only comparable with each other. The last row uses the shared validation set (12,145 vehicles).

| Run | Settings | Training data | Val ADE | Val FDE |
| --- | --- | --- | --- | --- |
| `lstm_a` | hidden 128, up to 30 epochs | 50 files | 0.692 | 1.936 |
| `lstm_long` | hidden 128, up to 60 epochs | 50 files | 0.680 | 1.913 |
| `lstm_h256` | hidden 256 | 50 files | 0.673 | 1.896 |
| `lstm_res` | residual, hidden 128 | 50 files | 0.672 | 1.885 |
| `lstm_res_h256` | residual, hidden 256 | 50 files | 0.655 | 1.843 |
| `lstm_res_h256_big` | residual, hidden 256 | 200 files | 0.631 | 1.782 |
| **`lstm_res_h256_1000`** | residual, hidden 256 | **1,000 files** | **0.615** | **1.738** |

The five 50-file runs are the tuning comparison. The 200-file run was a single confirmation run of the best setting, and the 1,000-file run is the final model. Model selection used validation ADE only. Histories and checkpoints of the earlier runs are in `runs/`. The 200-file test evaluation is kept in `results/final/` for reference (it used the earlier rebuilt test set of 12,555 vehicles, with ADE 0.631 and FDE 1.789).

## Model

`lstm_model.py`, class `LSTMPredictor`:

- Input: `[batch, 11, 6]`, with features x, y, vx, vy, and the sin and cos of the heading change. Inputs are standardized with the training-set mean and standard deviation, which are stored inside the checkpoint.
- Encoder: 2-layer LSTM, hidden size 256, dropout 0.1.
- Head: Linear(256, 256), ReLU, Dropout, Linear(256, 60), reshaped to 30 (x, y) points. All 30 points are predicted in one shot.
- **Residual mode** (`--residual`): the network predicts a correction added to a constant-velocity path computed from the last two observed positions.
- Loss: ADE itself (mean Euclidean distance over all 30 steps).
- About 0.88 million parameters (877,884).
- Training: Adam, learning rate 1e-3, halved after 2 epochs without improvement, batch size 1024, gradient clipping at 1.0, early stopping after 6 epochs without improvement in validation ADE, seed 0.

## Data

The data is built with `fetch_convert.py` from the parent folder, so it has the same format as the Transformer work:

- Waymo Open Motion Dataset v1.3.1, vehicles only, observed at all 41 steps (11 past, 30 future).
- Each vehicle is centered at its current position and rotated so its heading faces +x.
- Vehicles that move less than 2 m over the 3 s horizon count as parked, and only a random 10% of them are kept (seeded by the file index in the conversion script).
- **Training:** all 1,000 training files (4,086,321 samples), the same as the Transformer.
- **Validation:** Waymo validation files 00000-00004 (12,145 vehicles).
- **Test:** Waymo validation files 00005-00009 (12,700 vehicles), because Waymo's own test split hides the future.

The validation and test files are the exact `.npz` files used for the Transformer. Re-converting them can keep a slightly different random sample of parked cars (for example 12,190 and 12,555 vehicles in my own rebuild), so use the shared files when comparing with the numbers above.

The Waymo data is **not** included in this repository, because of the dataset license and its size. Register at [waymo.com/open](https://waymo.com/open) to get access.

## Files in this folder

| File | Purpose |
| --- | --- |
| `lstm_model.py` | LSTM model, ADE loss, normalization, checkpoint saving and loading |
| `train_lstm_arrays.py` | Trains the LSTM on a folder of converted `.npz` files |
| `evaluate_test_arrays.py` | ADE/FDE with bootstrap confidence intervals, constant-velocity baseline, paired differences, figures, saved predictions |
| `array_data.py` | Loads `.npz` data (a single file, two `.npy` files, or a folder of per-file `.npz` files) and checks shapes |
| `baselines.py` | Constant-velocity baselines |
| `common.py` | ADE/FDE and bootstrap helpers |
| `plots.py` | Loss curves, bar charts, trajectory overlays |
| `make_fake_arrays.py` | Makes fake data in the right format, for testing the scripts only |
| `lstm_literature_notes.md` | Notes for the related-work section |
| `results/final_1000/` | Final results, figures and training history (1,000 files) |
| `results/final/`, `runs/` | Earlier tuning runs and the 200-file evaluation, for reference |

The checkpoints of the earlier runs (`runs/*/best.pt`, about 3.5 MB each) are committed. **The final 1,000-file checkpoint and its prediction arrays (`pred_lstm.npy`, `per_example_errors.npz`) are not committed**, because the repository's `.gitignore` excludes `*.pt`, `*.npy` and `*.npz`. They are re-created by steps 2 and 3 below. Download link for the final checkpoint: **[add link, or commit it with `git add -f`]**.

## How to reproduce

Requirements: Python 3.10+ and a GPU (about 30-45 s per epoch on an NVIDIA RTX 6000 with 1,000 files).

```bash
pip install torch numpy pandas matplotlib protobuf
```

**1. Build the training data** (run from the repository root; needs Waymo access and `gsutil`). Put the shared validation and test files in `data/val` and `data/test`.

```bash
python fetch_convert.py --split training --start 0 --end 1000 --out data/train
```

**2. Train the final model** (run from this folder):

```bash
cd lstm
python train_lstm_arrays.py --train ../data/train --val ../data/val --out runs/lstm_res_h256_1000 \
    --epochs 100 --batch_size 1024 --residual --hidden 256
```

**3. Evaluate on the test set (once, after tuning):**

```bash
python evaluate_test_arrays.py --test ../data/test --ckpt runs/lstm_res_h256_1000/best.pt --out results/final_1000
```

It should print `Test cars: 12700` and `Baseline check ... MATCH`. This writes `summary.csv`, `paired_differences.csv`, `per_example_errors.npz`, `pred_lstm.npy` (shape 12,700 x 30 x 2) and the figures.

**4. Combined analysis with the Transformer** (from the repository root, after step 3 has created `pred_lstm.npy`):

```bash
python analyze.py --data data --runs runs_1000 --split test --lstm_pred lstm/results/final_1000/pred_lstm.npy
```

**Quick check without Waymo data:**

```bash
python make_fake_arrays.py --out fake --n 20000
python train_lstm_arrays.py --train fake/train.npz --val fake/val.npz --out runs/test --epochs 3
```

The fake data only tests that the code runs. Do not use its numbers.

## Limitations

- The final configuration was trained once, with a single random seed. The confidence intervals above capture test-set sampling variability, not training variability.
- Settings were tuned on 50 files (with one confirmation run on 200 files) and then reused for 1,000 files without further tuning.
- The LSTM and the Transformer used different training recipes (optimizer, batch size, epochs), and only the LSTM was tuned. The Transformer was trained for 10 epochs with a fixed configuration. The 0.040 m ADE gap between the two should therefore be read as a comparison of two setups, not of the two architectures alone.
- The LSTM predicts a single trajectory. It is comparable with the single-path Transformer, not with the multi-path model scored on minADE@3.
- No map or neighboring vehicles are used, so that the LSTM, constant velocity and the Transformer see the same inputs.
- The test set was used once for the final model, after it had been chosen on validation data.

## Acknowledgements

Data: Waymo Open Motion Dataset. Data conversion, the shared validation and test files, and the 1,000-file training run: Abdulahi Taiwo. Course: CSCE 883 Machine Learning, Prof. Jianjun Hu.

*Author: Pallavi Aashadapu*

