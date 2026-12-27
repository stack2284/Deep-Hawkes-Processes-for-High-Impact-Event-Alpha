import argparse
import os
import time
import torch

from data import (
    DEFAULT_TRAIN_FRAC,
    DEFAULT_VAL_FRAC,
    EVENT_BUY_EXEC,
    EVENT_SELL_EXEC,
    NUM_EVENT_TYPES,
    load_lobster_split,
)
from model import NeuralHawkesModel, get_device

DEFAULT_MSG_PATH = "Dataset/AMZN_2012-06-21_34200000_57600000_message_5.csv"
DEFAULT_OB_PATH = "Dataset/AMZN_2012-06-21_34200000_57600000_orderbook_5.csv"
DEFAULT_WEIGHTS_PATH = "build/hawkes_weights.pth"


def load_trained_model(
    weights_path,
    device=None,
    num_event_types=NUM_EVENT_TYPES,
    embedding_dim=16,
    hidden_dim=64,
):
    """Load trained NeuralHawkesModel weights, raising FileNotFoundError if missing."""
    device = device if device is not None else get_device()
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Model weights not found at '{weights_path}'. Run `python3 train.py` first."
        )

    model = NeuralHawkesModel(
        num_event_types=num_event_types,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
    ).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def simulate_live_market(
    message_path,
    orderbook_path,
    model,
    device=None,
    cash=100000.00,
    FEE_PER_TRADE=0.5,
    HAWKES_VOLATILITY_THRESHOLD=15.0,
    OBI_CONFIDENCE_THRESHOLD=0.3,
    split="test",
    seq_len=50,
    train_frac=DEFAULT_TRAIN_FRAC,
    val_frac=DEFAULT_VAL_FRAC,
    nrows=None,
    log_every=2000,
):
    if device is None:
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else get_device()
    start_time = time.time()

    df_msg, df_ob = load_lobster_split(
        message_path,
        orderbook_path=orderbook_path,
        split=split,
        train_frac=train_frac,
        val_frac=val_frac,
        nrows=nrows,
    )

    ask_prices = (df_ob['AskP1'] / 10000.0).to_numpy()
    bid_prices = (df_ob['BidP1'] / 10000.0).to_numpy()
    obi_array = df_ob['OBI'].to_numpy()
    mapped_types = df_msg['MappedType'].to_numpy()
    time_deltas = df_msg['TimeDelta'].to_numpy()

    initial_cash = cash
    inventory = 0
    fees_paid = 0.0
    trades_executed = 0
    current_bid = 0.0

    model.eval()
    c_post, o_post, decay_rate = model.init_state(1, device=device)
    zero_dt = torch.zeros((1, 1), dtype=c_post.dtype, device=device)

    print(f"--- Streaming Market Data ({split} split, {len(mapped_types)} ticks) ---")

    with torch.no_grad():
        for idx in range(len(mapped_types)):
            if idx > 0 and idx % seq_len == 0:
                c_post, o_post, decay_rate = model.init_state(1, device=device)

            current_ask = ask_prices[idx]
            current_bid = bid_prices[idx]
            current_obi = obi_array[idx]

            # 1. Advance Hawkes state to t_idx and incorporate observed event idx
            dt = torch.tensor([[time_deltas[idx]]], dtype=c_post.dtype, device=device)
            _, h_pre, c_pre = model.predict_step(c_post, o_post, decay_rate, dt)
            event_idx = torch.tensor([mapped_types[idx]], dtype=torch.long, device=device)
            _, c_post, o_post, decay_rate = model.update_step(event_idx, h_pre, c_pre)

            # 2. Evaluate post-event intensity lambda(t_idx^+) aligned with post-event book row idx
            intensities, _, _ = model.predict_step(c_post, o_post, decay_rate, zero_dt)
            buy_intensity = intensities[0, EVENT_BUY_EXEC].item()
            sell_intensity = intensities[0, EVENT_SELL_EXEC].item()

            # 3. Toy threshold rule on aligned post-event intensity and Level-1 book
            if (
                buy_intensity > HAWKES_VOLATILITY_THRESHOLD
                and current_obi > OBI_CONFIDENCE_THRESHOLD
                and inventory == 0
            ):
                inventory = 100
                cash -= inventory * current_ask
                cash -= FEE_PER_TRADE
                trades_executed += 1
                fees_paid += FEE_PER_TRADE
            elif (
                sell_intensity > HAWKES_VOLATILITY_THRESHOLD
                and current_obi < -OBI_CONFIDENCE_THRESHOLD
                and inventory > 0
            ):
                cash += inventory * current_bid
                cash -= FEE_PER_TRADE
                inventory = 0
                trades_executed += 1
                fees_paid += FEE_PER_TRADE

            if log_every and idx % log_every == 0:
                mtm_value = cash + (inventory * current_bid)
                print(
                    f"Tick {idx:06d} | Capital: ${mtm_value:.2f} | Pos: {inventory} | "
                    f"OBI: {current_obi:+.2f} | Buy_Int: {buy_intensity:.4f} | "
                    f"Sell_Int: {sell_intensity:.4f} | Trades: {trades_executed}"
                )

    final_value = cash + (inventory * current_bid)
    net_profit = final_value - initial_cash
    elapsed = time.time() - start_time

    print("\n--- Backtest Complete ---")
    print(f"Time Elapsed:     {elapsed:.2f} seconds")
    print(f"Total Trades:     {trades_executed}")
    print(f"Total Fees Paid:  ${fees_paid:.2f}")
    print(f"Ending Capital:   ${final_value:.2f}")
    print(f"Net Profit:       ${net_profit:.2f}")

    return {
        "ticks": len(mapped_types),
        "trades": trades_executed,
        "fees_paid": fees_paid,
        "ending_capital": final_value,
        "net_profit": net_profit,
        "elapsed": elapsed,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run event-driven Hawkes + OBI replay on test split.")
    parser.add_argument("--message", default=DEFAULT_MSG_PATH, help="Path to LOBSTER message CSV.")
    parser.add_argument("--orderbook", default=DEFAULT_OB_PATH, help="Path to LOBSTER orderbook CSV.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS_PATH, help="Path to trained weights.")
    parser.add_argument("--seq-len", type=int, default=50, help="State reset interval.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional cap on CSV rows read.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = get_device()
    model = load_trained_model(args.weights, device=device)
    print(f"Loaded trained weights from '{args.weights}'")
    simulate_live_market(
        message_path=args.message,
        orderbook_path=args.orderbook,
        model=model,
        device=device,
        split="test",
        seq_len=args.seq_len,
        nrows=args.nrows,
    )
