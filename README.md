# FM-CapstoneProject

Cross-domain adaptation of [`AutonLab/MOMENT-1-small`](https://huggingface.co/AutonLab/MOMENT-1-small) for three time-series tasks:

- **ADFTD-RS EEG**: 3-class dementia classification (AD / FTD / HC), evaluated with subject-level macro-F1.
- **TS-Arena Weather**: multivariate forecasting, evaluated with standardized RMSE.
- **StockNet**: binary movement classification from numerical OHLCV windows, evaluated with macro-F1.

Pretrained Checkpoints are available [here](https://github.com/KevinRichard1/FM-CapstoneProject/releases/tag/checkpoints)

## Repository Layout

```text
src/
  data/          dataset prep/validation
  datasets/      PyTorch datasets
  models/        MOMENT model wrappers
  training/      baselines, MOMENT training, augmentation
  evaluation/    metrics and final comparison builder
  utils/         logging/reproducibility
configs/         pinned config files
outputs/         generated metrics/predictions/figures/checkpoints (mostly gitignored)
```

## Setup

```bash
pip install -r requirements.txt
```

## Reproduction

Run commands from the repository root. The commands below use the project venv Python on Windows.

### 1. Prepare datasets / splits

```bash
python -m src.data.prepare_eeg
python -m src.data.prepare_weather
python -m src.data.prepare_stocknet
python -m src.data.validate_splits
```

### 2. Run non-FM baselines

```bash
python -m src.training.train_baseline --dataset all
```

### 3. Run MOMENT experiments

```bash
# EEG: split-LR LoRA (headline)
python -m src.training.train_moment --dataset eeg --methods lora --run-tag headlr1e3 --lr-head 1e-3 --lr-lora 1e-4 --seed 42 --batch-size 8 --max-epochs 3 --patience 2 --train-limit 3000 --val-limit 1500 --test-limit 3000

# Weather: LoRA (headline)
python -m src.training.train_moment --dataset weather --methods lora --seed 42 --batch-size 8 --max-epochs 3 --patience 2 --train-limit 2000 --val-limit 1000 --test-limit 2000

# StockNet: linear probe (headline)
python -m src.training.train_moment --dataset stocknet --methods linear --seed 42 --batch-size 8 --max-epochs 3 --patience 2 --train-limit 3000 --val-limit 1500 --test-limit 3000
```
Outputs are written under `outputs/` (metrics, figures, predictions, checkpoints). Large/generated artifacts are gitignored by default.
