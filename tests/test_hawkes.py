import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backtest
from backtest import load_trained_model, simulate_live_market
from data import (
    EVENT_ASK_ADD,
    EVENT_BID_ADD,
    EVENT_BUY_EXEC,
    EVENT_CANCEL,
    EVENT_SELL_EXEC,
    NUM_EVENT_TYPES,
    load_lobster_messages,
    load_lobster_orderbook,
    load_lobster_split,
    map_lobster_events,
)
from evaluate import plot_model_brain
from loss import HawkesLogLikelihoodLoss
from model import NeuralHawkesModel
from train import train_hawkes_model

MSG_CSV = REPO_ROOT / "Dataset" / "AMZN_2012-06-21_34200000_57600000_message_5.csv"
OB_CSV = REPO_ROOT / "Dataset" / "AMZN_2012-06-21_34200000_57600000_orderbook_5.csv"


def test_lobster_event_mapping_bounds_and_direction():
    types = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 7]
    dirs = [1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1]
    expected = [
        EVENT_BID_ADD,
        EVENT_ASK_ADD,
        EVENT_CANCEL,
        EVENT_CANCEL,
        EVENT_CANCEL,
        EVENT_CANCEL,
        EVENT_BUY_EXEC,   # Execution of resting sell limit -> buyer-initiated
        EVENT_SELL_EXEC,  # Execution of resting buy limit  -> seller-initiated
        EVENT_BUY_EXEC,   # Hidden execution of sell limit  -> buyer-initiated
        EVENT_SELL_EXEC,  # Hidden execution of buy limit   -> seller-initiated
        EVENT_CANCEL,     # Trading halt safely mapped inside 0..4
    ]
    mapped = map_lobster_events(types, dirs)
    assert mapped.tolist() == expected
    assert mapped.min() >= 0
    assert mapped.max() < NUM_EVENT_TYPES

    df = load_lobster_messages(str(MSG_CSV), nrows=500)
    assert df["MappedType"].min() >= 0
    assert df["MappedType"].max() < NUM_EVENT_TYPES
    # Row 0 of AMZN sample is Type=5, Direction=-1 -> buyer-initiated execution (3)
    assert df["MappedType"].iloc[0] == EVENT_BUY_EXEC
    # Row 2 (line 3) of AMZN sample is Type=1, Direction=-1 -> ask limit add (1), not -1
    assert df["MappedType"].iloc[2] == EVENT_ASK_ADD


def test_time_delta_and_orderbook_level1_columns():
    df_msg = load_lobster_messages(str(MSG_CSV), nrows=200)
    expected_td = np.clip(df_msg["Time"].diff().fillna(0.0).to_numpy(), a_min=1e-9, a_max=None)
    assert np.allclose(df_msg["TimeDelta"].to_numpy(), expected_td, atol=1e-12)
    assert (df_msg["TimeDelta"] >= 1e-9).all()
    # Must be inter-event deltas, not seconds-since-midnight timestamps (~34,200+)
    assert df_msg["TimeDelta"].max() < 1000.0
    assert df_msg["Time"].min() > 34000.0

    df_ob = load_lobster_orderbook(str(OB_CSV), nrows=200)
    assert list(df_ob.columns) == ["AskP1", "AskS1", "BidP1", "BidS1", "OBI"]
    # First row Level-1 quotes in AMZN_2012-06-21 orderbook_5.csv
    assert df_ob["AskP1"].iloc[0] == 2239500
    assert df_ob["AskS1"].iloc[0] == 100
    assert df_ob["BidP1"].iloc[0] == 2231800
    assert df_ob["BidS1"].iloc[0] == 100
    assert (df_ob["AskP1"] > df_ob["BidP1"]).all()
    assert (df_ob["OBI"] >= -1.0).all() and (df_ob["OBI"] <= 1.0).all()


def test_chronological_splits_have_no_overlap():
    df_train = load_lobster_split(str(MSG_CSV), split="train", nrows=500)
    df_val = load_lobster_split(str(MSG_CSV), split="val", nrows=500)
    df_test = load_lobster_split(str(MSG_CSV), split="test", nrows=500)

    assert len(df_train) + len(df_val) + len(df_test) == 500
    assert len(df_train) > 0 and len(df_val) > 0 and len(df_test) > 0
    assert df_train["Time"].max() <= df_val["Time"].min()
    assert df_val["Time"].max() <= df_test["Time"].min()


def test_model_causality_perturbation_and_zero_gradient():
    torch.manual_seed(0)
    model = NeuralHawkesModel(num_event_types=NUM_EVENT_TYPES, embedding_dim=8, hidden_dim=16)

    batch_size, seq_len = 2, 12
    k = 5
    events_a = torch.randint(0, NUM_EVENT_TYPES, (batch_size, seq_len))
    events_b = events_a.clone()
    events_b[:, k] = (events_a[:, k] + 1) % NUM_EVENT_TYPES
    time_deltas = torch.rand(batch_size, seq_len) * 0.2 + 1e-3

    # 1. Perturbation check: changing event k must not alter outputs at steps <= k
    _, _, int_a, grid_a = model(events_a, time_deltas)
    _, _, int_b, grid_b = model(events_b, time_deltas)

    assert torch.allclose(int_a[:, : k + 1, :], int_b[:, : k + 1, :], atol=1e-6)
    assert torch.allclose(grid_a[:, : k + 1, :, :], grid_b[:, : k + 1, :, :], atol=1e-6)
    assert not torch.allclose(int_a[:, k + 1, :], int_b[:, k + 1, :], atol=1e-6)

    # 2. Zero-gradient check: intensities[:, k] must have zero gradient w.r.t. input embeddings >= k
    captured = {}

    def capture_embedding(_module, _inp, out):
        out.retain_grad()
        captured["x_seq"] = out

    handle = model.embedding.register_forward_hook(capture_embedding)
    try:
        model.zero_grad()
        _, _, intensities, interval_intensities = model(events_a, time_deltas)
        target = intensities[:, k, :].sum() + interval_intensities[:, k, :, :].sum()
        target.backward()
    finally:
        handle.remove()

    grad = captured["x_seq"].grad
    assert grad is not None
    assert torch.all(grad[:, k:, :] == 0.0)
    assert grad[:, :k, :].abs().sum().item() > 0.0


def test_incremental_step_matches_forward():
    torch.manual_seed(1)
    model = NeuralHawkesModel(num_event_types=NUM_EVENT_TYPES, embedding_dim=8, hidden_dim=16)
    model.eval()

    seq_len = 15
    events = torch.randint(0, NUM_EVENT_TYPES, (1, seq_len))
    time_deltas = torch.rand(1, seq_len) * 0.2 + 1e-3

    with torch.no_grad():
        _, _, fwd_intensities, _ = model(events, time_deltas)

        c_post, o_post, decay_rate = model.init_state(1)
        step_intensities = []
        for t in range(seq_len):
            dt = time_deltas[:, t : t + 1]
            lam, h_pre, c_pre = model.predict_step(c_post, o_post, decay_rate, dt)
            step_intensities.append(lam)
            _, c_post, o_post, decay_rate = model.update_step(events[:, t], h_pre, c_pre)
        step_intensities = torch.stack(step_intensities, dim=1)

    assert torch.allclose(fwd_intensities, step_intensities, atol=1e-5)


def test_loss_trapezoidal_integral_and_decay_gradient():
    criterion = HawkesLogLikelihoodLoss(eps=1e-9)

    # Analytical check on linearly decaying intensity: 4.0 at u=0 -> 2.0 at u=1
    u = torch.linspace(0.0, 1.0, steps=9).view(1, 1, 9, 1)
    grid = (4.0 - 2.0 * u).expand(1, 1, 9, NUM_EVENT_TYPES).clone()
    endpoint = grid[:, :, -1, :]  # 2.0 everywhere
    events = torch.zeros(1, 1, dtype=torch.long)
    dt = torch.tensor([[0.5]], dtype=torch.float32)
    mask = torch.ones(1, 1, dtype=torch.bool)

    loss_trap = criterion(endpoint, events, dt, mask, interval_intensities=grid)
    loss_rect = criterion(endpoint, events, dt, mask, interval_intensities=None)

    # Exact integral over [0, 0.5] of 5 * (4 - 4*tau) dtau = 5 * 3 * 0.5 = 7.5
    expected_trap = -(math.log(2.0 + 1e-9) - 7.5)
    expected_rect = -(math.log(2.0 + 1e-9) - 5.0)
    assert math.isclose(loss_trap.item(), expected_trap, rel_tol=1e-5)
    assert math.isclose(loss_rect.item(), expected_rect, rel_tol=1e-5)
    assert loss_trap.item() > loss_rect.item()

    # Verify decay_weight receives finite non-zero gradients through model + loss
    torch.manual_seed(2)
    model = NeuralHawkesModel(num_event_types=NUM_EVENT_TYPES, embedding_dim=8, hidden_dim=16)
    seq_events = torch.randint(0, NUM_EVENT_TYPES, (4, 10))
    seq_dt = torch.rand(4, 10) * 0.3 + 1e-3
    seq_mask = torch.ones(4, 10, dtype=torch.bool)

    _, _, intensities, interval_intensities = model(seq_events, seq_dt)
    loss = criterion(intensities, seq_events, seq_dt, seq_mask, interval_intensities)
    loss.backward()

    decay_grad = model.cell.decay_weight.weight.grad
    assert decay_grad is not None
    assert torch.isfinite(decay_grad).all()
    assert decay_grad.abs().sum().item() > 0.0


def test_missing_weights_raise_clear_error(tmp_path):
    missing_weights = str(tmp_path / "does_not_exist.pth")

    with pytest.raises(FileNotFoundError, match="train.py"):
        plot_model_brain(
            message_path=str(MSG_CSV),
            model_weights_path=missing_weights,
            device=torch.device("cpu"),
            nrows=200,
            show=False,
        )

    with pytest.raises(FileNotFoundError, match="train.py"):
        load_trained_model(missing_weights, device=torch.device("cpu"))


def test_end_to_end_smoke_train_eval_backtest(tmp_path):
    torch.manual_seed(42)
    cpu = torch.device("cpu")
    weights_path = tmp_path / "hawkes_smoke.pth"
    plot_path = tmp_path / "eval_smoke.png"

    train_res = train_hawkes_model(
        DATA_PATH=str(MSG_CSV),
        OUTPUT_PATH=str(weights_path),
        BATCH_SIZE=8,
        SEQ_LEN=20,
        EMBEDDING_DIM=8,
        HIDDEN_DIM=16,
        EPOCHS=2,
        LEARNING_RATE=1e-3,
        nrows=400,
        device=cpu,
    )
    assert weights_path.is_file()
    assert np.isfinite(train_res["train_loss"])
    assert train_res["val_loss"] is not None and np.isfinite(train_res["val_loss"])

    eval_res = plot_model_brain(
        message_path=str(MSG_CSV),
        model_weights_path=str(weights_path),
        device=cpu,
        split="test",
        max_events=60,
        seq_len=20,
        embedding_dim=8,
        hidden_dim=16,
        nrows=400,
        save_path=str(plot_path),
        show=False,
    )
    assert plot_path.is_file() and plot_path.stat().st_size > 0
    assert eval_res["num_events"] == 60
    assert len(eval_res["buy_intensities"]) == 60
    assert len(eval_res["sell_intensities"]) == 60

    model = load_trained_model(
        str(weights_path),
        device=cpu,
        embedding_dim=8,
        hidden_dim=16,
    )
    bt_res = simulate_live_market(
        message_path=str(MSG_CSV),
        orderbook_path=str(OB_CSV),
        model=model,
        device=cpu,
        split="test",
        seq_len=20,
        nrows=400,
        log_every=0,
    )
    assert bt_res["ticks"] == 60
    assert np.isfinite(bt_res["ending_capital"])
    assert np.isfinite(bt_res["net_profit"])


def test_backtest_aligns_post_event_intensity_with_orderbook(tmp_path):
    msg_csv = tmp_path / "msg.csv"
    ob_csv = tmp_path / "ob.csv"

    # Row 0: buyer-initiated execution (Type=4, Direction=-1 -> EVENT_BUY_EXEC)
    # Row 1: seller-initiated execution (Type=4, Direction=1 -> EVENT_SELL_EXEC)
    msg_csv.write_text(
        "34200.1,4,1,100,1000000,-1\n"
        "34200.2,4,2,100,1010000,1\n",
        encoding="utf-8",
    )
    # Post-event Level-1 snapshots after each message:
    # Row 0: Ask=$100.00 (size 10), Bid=$99.00 (size 90)  -> OBI = +0.8
    # Row 1: Ask=$102.00 (size 90), Bid=$101.00 (size 10) -> OBI = -0.8
    ob_csv.write_text(
        "1000000,10,990000,90\n"
        "1020000,90,1010000,10\n",
        encoding="utf-8",
    )

    class _PostEventSpyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.predict_calls = []

        def init_state(self, batch_size, device=None, dtype=None):
            device = device if device is not None else self.anchor.device
            dtype = dtype if dtype is not None else self.anchor.dtype
            c_post = torch.full((batch_size, 1), -1.0, device=device, dtype=dtype)
            o_post = torch.zeros((batch_size, 1), device=device, dtype=dtype)
            decay_rate = torch.ones((batch_size, 1), device=device, dtype=dtype)
            return c_post, o_post, decay_rate

        def predict_step(self, c_post, o_post, decay_rate, dt):
            state_event = int(round(c_post[0, 0].item()))
            dt_val = float(dt[0, 0].item())
            self.predict_calls.append((state_event, dt_val))

            intensities = torch.zeros((1, NUM_EVENT_TYPES), device=c_post.device, dtype=c_post.dtype)
            if dt_val == 0.0 and state_event == EVENT_BUY_EXEC:
                intensities[0, EVENT_BUY_EXEC] = 20.0
            elif dt_val == 0.0 and state_event == EVENT_SELL_EXEC:
                intensities[0, EVENT_SELL_EXEC] = 20.0
            return intensities, c_post.clone(), c_post.clone()

        def update_step(self, event_type, h_pre, c_pre):
            ev = event_type.to(device=c_pre.device, dtype=c_pre.dtype).view(-1, 1)
            return ev, ev, torch.zeros_like(ev), torch.ones_like(ev)

    model = _PostEventSpyModel()
    bt_res = simulate_live_market(
        message_path=str(msg_csv),
        orderbook_path=str(ob_csv),
        model=model,
        device=torch.device("cpu"),
        cash=100000.0,
        FEE_PER_TRADE=0.5,
        HAWKES_VOLATILITY_THRESHOLD=15.0,
        OBI_CONFIDENCE_THRESHOLD=0.3,
        split="all",
        seq_len=50,
        log_every=0,
    )

    assert bt_res["ticks"] == 2
    assert bt_res["trades"] == 2
    assert math.isclose(bt_res["fees_paid"], 1.0, rel_tol=1e-9)
    assert math.isclose(bt_res["net_profit"], 99.0, rel_tol=1e-9)
    assert math.isclose(bt_res["ending_capital"], 100099.0, rel_tol=1e-9)
    assert len(model.predict_calls) == 4
    assert model.predict_calls[0][0] == -1 and model.predict_calls[0][1] > 0.0
    assert model.predict_calls[1] == (EVENT_BUY_EXEC, 0.0)
    assert model.predict_calls[2][0] == EVENT_BUY_EXEC and math.isclose(
        model.predict_calls[2][1], 0.1, rel_tol=1e-5
    )
    assert model.predict_calls[3] == (EVENT_SELL_EXEC, 0.0)


def test_simulate_live_market_defaults_to_model_device(monkeypatch):
    torch.manual_seed(0)
    cpu_model = NeuralHawkesModel(num_event_types=NUM_EVENT_TYPES, embedding_dim=8, hidden_dim=16)

    # Simulate an MPS/CUDA host where get_device() differs from the CPU model's device.
    monkeypatch.setattr(backtest, "get_device", lambda: torch.device("meta"))

    bt_res = simulate_live_market(
        message_path=str(MSG_CSV),
        orderbook_path=str(OB_CSV),
        model=cpu_model,
        device=None,
        split="test",
        seq_len=20,
        nrows=200,
        log_every=0,
    )
    assert bt_res["ticks"] == 30
    assert np.isfinite(bt_res["ending_capital"])

    # Fall back to get_device() only when the model has no parameters.
    class _ParameterlessModel(torch.nn.Module):
        def init_state(self, batch_size, device=None, dtype=None):
            z = torch.zeros((batch_size, 1), device=device, dtype=dtype or torch.float32)
            return z, z, torch.ones_like(z)

        def predict_step(self, c_post, o_post, decay_rate, dt):
            intensities = torch.zeros((1, NUM_EVENT_TYPES), device=c_post.device, dtype=c_post.dtype)
            return intensities, c_post, c_post

        def update_step(self, event_type, h_pre, c_pre):
            return h_pre, c_pre, torch.zeros_like(c_pre), torch.ones_like(c_pre)

    fallback_called = []

    def _fake_get_device():
        fallback_called.append(True)
        return torch.device("cpu")

    monkeypatch.setattr(backtest, "get_device", _fake_get_device)
    bt_no_param = simulate_live_market(
        message_path=str(MSG_CSV),
        orderbook_path=str(OB_CSV),
        model=_ParameterlessModel(),
        device=None,
        split="test",
        seq_len=20,
        nrows=200,
        log_every=0,
    )
    assert fallback_called == [True]
    assert bt_no_param["ticks"] == 30
    assert bt_no_param["trades"] == 0
