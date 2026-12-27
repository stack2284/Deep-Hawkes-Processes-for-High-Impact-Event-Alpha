import argparse
import os
import sys
import matplotlib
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
DEFAULT_WEIGHTS_PATH = "build/hawkes_weights.pth"


def plot_model_brain(
    message_path,
    model_weights_path,
    device=None,
    split="test",
    max_events=1000,
    seq_len=50,
    embedding_dim=16,
    hidden_dim=64,
    train_frac=DEFAULT_TRAIN_FRAC,
    val_frac=DEFAULT_VAL_FRAC,
    nrows=None,
    save_path=None,
    show=True,
):
    device = device if device is not None else get_device()

    if not os.path.isfile(model_weights_path):
        raise FileNotFoundError(
            f"Model weights not found at '{model_weights_path}'. Run `python3 train.py` first."
        )

    print(f"--- Loading '{split}' Split Data for Visualization ---")
    df = load_lobster_split(
        message_path,
        split=split,
        train_frac=train_frac,
        val_frac=val_frac,
        nrows=nrows,
    )
    if max_events is not None:
        df = df.iloc[:max_events].reset_index(drop=True)

    model = NeuralHawkesModel(NUM_EVENT_TYPES, embedding_dim, hidden_dim).to(device)
    state_dict = torch.load(model_weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    prices = (df['Price'] / 10000.0).to_numpy()
    mapped_types = df['MappedType'].to_numpy()
    time_deltas = df['TimeDelta'].to_numpy()
    times = df['Time'].to_numpy()

    c_post, o_post, decay_rate = model.init_state(1, device=device)
    buy_intensities = []
    sell_intensities = []

    print(f"--- Running Causal Inference on {len(mapped_types)} Test Events ---")
    with torch.no_grad():
        for idx in range(len(mapped_types)):
            if idx > 0 and idx % seq_len == 0:
                c_post, o_post, decay_rate = model.init_state(1, device=device)

            dt = torch.tensor([[time_deltas[idx]]], dtype=torch.float32, device=device)
            # Predict intensity BEFORE observing event idx
            intensities, h_pre, c_pre = model.predict_step(c_post, o_post, decay_rate, dt)
            buy_intensities.append(intensities[0, EVENT_BUY_EXEC].item())
            sell_intensities.append(intensities[0, EVENT_SELL_EXEC].item())

            # Update state AFTER observing event idx
            event_idx = torch.tensor([mapped_types[idx]], dtype=torch.long, device=device)
            _, c_post, o_post, decay_rate = model.update_step(event_idx, h_pre, c_pre)

    if not show and "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("--- Rendering Plot ---")
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    ax1.plot(times, prices, color='black', linewidth=1)
    ax1.set_ylabel("Price ($)")
    ax1.set_title(f"LOBSTER Microstructure & Neural Hawkes Predictions ({split} split)")
    ax1.grid(True, alpha=0.3)

    buy_exec_times = times[mapped_types == EVENT_BUY_EXEC]
    sell_exec_times = times[mapped_types == EVENT_SELL_EXEC]

    ax2.scatter(buy_exec_times, [1] * len(buy_exec_times), color='green', marker='^', label='True Buy Exec')
    ax2.scatter(sell_exec_times, [-1] * len(sell_exec_times), color='red', marker='v', label='True Sell Exec')
    ax2.set_yticks([-1, 1])
    ax2.set_yticklabels(["Sell Exec", "Buy Exec"])
    ax2.set_ylabel("Market Events")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    ax3.plot(times, buy_intensities, color='green', alpha=0.7, label='Predicted Buy Intensity (\u03BB)')
    ax3.plot(times, sell_intensities, color='red', alpha=0.7, label='Predicted Sell Intensity (\u03BB)')
    ax3.set_ylabel("Intensity")
    ax3.set_xlabel("Time (Seconds past midnight)")
    ax3.legend(loc="upper right")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        out_dir = os.path.dirname(save_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved evaluation plot to '{save_path}'")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "num_events": len(mapped_types),
        "buy_intensities": buy_intensities,
        "sell_intensities": sell_intensities,
        "save_path": save_path,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate and plot Neural Hawkes predictions on test split.")
    parser.add_argument("--data", default=DEFAULT_MSG_PATH, help="Path to LOBSTER message CSV.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS_PATH, help="Path to trained weights.")
    parser.add_argument("--max-events", type=int, default=1000, help="Number of test events to plot.")
    parser.add_argument("--seq-len", type=int, default=50, help="State reset interval.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional cap on CSV rows read.")
    parser.add_argument("--save", default=None, help="Save plot to this path instead of blocking on GUI.")
    parser.add_argument("--show", action="store_true", help="Display plot window even when --save is set.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    show_plot = args.show or (args.save is None)
    plot_model_brain(
        message_path=args.data,
        model_weights_path=args.weights,
        device=get_device(),
        split="test",
        max_events=args.max_events,
        seq_len=args.seq_len,
        nrows=args.nrows,
        save_path=args.save,
        show=show_plot,
    )
