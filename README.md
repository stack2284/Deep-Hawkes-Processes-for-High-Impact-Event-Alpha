# Neural Hawkes Process on LOBSTER Order Book Events

A small PyTorch prototype that models limit order book event streams with a Continuous-Time LSTM (CT-LSTM) Neural Hawkes Process and replays predicted execution intensities alongside Level-1 order book imbalance (OBI).

No alpha, prediction accuracy, or trading performance is claimed. The included sample dataset covers a single stock (`AMZN`) on a single trading day (`2012-06-21`, 155,935 messages).

## Project Layout

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── Dataset/
│   ├── AMZN_2012-06-21_34200000_57600000_message_5.csv
│   ├── AMZN_2012-06-21_34200000_57600000_orderbook_5.csv
│   └── LOBSTER_SampleFiles_ReadMe.txt
├── tests/
│   └── test_hawkes.py
├── .gitignore
├── README.md
├── backtest.py
├── cell.py
├── data.py
├── evaluate.py
├── loss.py
├── model.py
├── requirements.txt
└── train.py
```

Generated artifacts such as trained weights (`build/hawkes_weights.pth`) and saved plots (`build/eval_plot.png`) are written under `build/`, which is git-ignored.

## How It Works

### 1. Shared LOBSTER Loader (`data.py`)

All scripts load LOBSTER files through shared helpers in `data.py`:

- **Message columns**: `Time`, `Type`, `OrderID`, `Size`, `Price`, `Direction`.
- **Inter-event gaps**: `TimeDelta = clip(Time.diff().fillna(0.0), 1e-9, None)`.
- **Event mapping** (following `Dataset/LOBSTER_SampleFiles_ReadMe.txt`):
  - `0`: Bid limit order submission (`Type == 1`, `Direction == 1`)
  - `1`: Ask limit order submission (`Type == 1`, `Direction == -1`)
  - `2`: Cancellation, deletion, or other (`Type in {2, 3}` or halt `7`)
  - `3`: Buyer-initiated execution (`Type in {4, 5}`, `Direction == -1`, executing a resting sell limit order)
  - `4`: Seller-initiated execution (`Type in {4, 5}`, `Direction == 1`, executing a resting buy limit order)
- **Top-of-book order book**: reads Level-1 columns `[0, 1, 2, 3]` (`AskP1`, `AskS1`, `BidP1`, `BidS1`) and computes `OBI = (BidS1 - AskS1) / (BidS1 + AskS1 + 1e-9)`.
- **Chronological split**: partitions the file in time order into 70% `train`, 15% `val`, and 15% `test` without overlap. `train.py` uses `train` and `val`; `evaluate.py` and `backtest.py` run only on the held-out `test` split.

### 2. Causal Continuous-Time Model (`cell.py`, `model.py`)

- `CTLSTMCell` decays the post-event cell state forward by elapsed time `dt` via `c_pre = c_post * exp(-decay_rate * dt)` and `h_pre = o_post * tanh(c_pre)`, then updates `(h_post, c_post, o_post, decay_rate)` after observing the next event.
- `NeuralHawkesModel` predicts causal pre-event intensities `lambda(t_i^-)` strictly from history up to `i - 1` and `dt_i` before feeding event `i` into the cell. The same `predict_step` / `update_step` interface is used in `evaluate.py` and `backtest.py`.
- `get_device()` selects `mps` (via `torch.backends.mps.is_available()`), then `cuda`, then `cpu`.

### 3. Negative Log-Likelihood (`loss.py`)

`HawkesLogLikelihoodLoss` computes average negative log-likelihood per valid event:

- **Event term**: `log(lambda_{e_i}(t_i^-) + eps)` for the observed event class `e_i`.
- **Integral penalty**: integrates total intensity over `(t_{i-1}, t_i]` using a composite trapezoidal rule over an evenly spaced grid evaluated along the exponentially decaying cell state (`interval_intensities`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

### 1. Train

Trains on the chronological `train` split (70%), monitors `val` NLL (15%), and saves the best validation checkpoint to `build/hawkes_weights.pth` (leaving the final 15% `test` split untouched):

```bash
python3 train.py
```

Default settings in `train.py`:

- `NUM_EVENT_TYPES = 5`
- `BATCH_SIZE = 64`
- `SEQ_LEN = 50`
- `EMBEDDING_DIM = 16`
- `HIDDEN_DIM = 64`
- `EPOCHS = 30`
- `LEARNING_RATE = 1e-3`
- `MAX_GRAD_NORM = 1.0`

Optional CLI flags include `--data`, `--output`, `--epochs`, `--batch-size`, `--seq-len`, `--lr`, and `--nrows`.

### 2. Evaluate and Plot (Test Split)

Loads trained weights (`weights_only=True`) and runs causal inference on the held-out `test` split (first 1,000 test events by default). Raises `FileNotFoundError` if weights are missing.

For headless environments, save directly to a file with `--save`:

```bash
python3 evaluate.py --save build/eval_plot.png
```

Omit `--save` (or add `--show`) to open an interactive matplotlib window.

### 3. Event-Driven Replay (Test Split)

Streams the held-out `test` split messages and Level-1 quotes using a toy threshold rule (long 100 shares when predicted buy execution intensity and OBI exceed thresholds; exit when sell execution intensity and negative OBI exceed thresholds). Raises `FileNotFoundError` if weights are missing instead of running with random weights:

```bash
python3 backtest.py
```

## Test

Run the offline test suite (event mapping and aggressor direction, `TimeDelta` and Level-1 order book parsing, chronological split isolation, perturbation and zero-gradient causality checks, trapezoidal integral loss, missing-weight error handling, and a short end-to-end train/eval/backtest smoke run):

```bash
pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs `pytest -v` on pushes and pull requests.

## Known Limits

- **Single stock, single day**: the included dataset is one day of `AMZN` (`2012-06-21`). It cannot establish cross-day or cross-ticker generalization, nor trading alpha.
- **Chunk resets**: hidden states reset every `SEQ_LEN` events (50 by default) during both training and sequential replay.
- **Simplified microstructure**: order size, price levels deeper than Level 1, queue priority, partial fills, market impact, and execution latency are not modeled.
- **Uncalibrated toy replay**: `backtest.py` uses fixed placeholder thresholds (`HAWKES_VOLATILITY_THRESHOLD = 15.0`, `OBI_CONFIDENCE_THRESHOLD = 0.3`, flat `$0.50` fee per trade) for illustration only.
- **No reported empirical results**: no accuracy, NLL, latency, PnL, or Sharpe metrics are claimed in this README.
