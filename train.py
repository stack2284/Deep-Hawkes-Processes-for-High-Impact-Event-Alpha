import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from data import (
    DEFAULT_TRAIN_FRAC,
    DEFAULT_VAL_FRAC,
    Hawkes_collate_fn,
    LobsterHawkesDataset,
    NUM_EVENT_TYPES as DEFAULT_NUM_EVENT_TYPES,
    get_split_bounds,
    load_lobster_messages,
)
from loss import HawkesLogLikelihoodLoss
from model import NeuralHawkesModel, get_device

DEFAULT_DATA_PATH = "Dataset/AMZN_2012-06-21_34200000_57600000_message_5.csv"
DEFAULT_WEIGHTS_PATH = "build/hawkes_weights.pth"


def evaluate_nll(model, dataloader, criterion, device):
    """Compute average NLL across a dataloader without gradient updates."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            time_deltas = batch["time_deltas"].to(device)
            event_types = batch["event_types"].to(device)
            mask = batch["mask"].to(device)

            _, _, intensities, interval_intensities = model(event_types, time_deltas)
            loss = criterion(
                intensities,
                event_types,
                time_deltas,
                mask,
                interval_intensities=interval_intensities,
            )
            batch_n = event_types.size(0)
            total_loss += loss.item() * batch_n
            total_samples += batch_n

    if total_samples == 0:
        return None
    return total_loss / total_samples


def train_hawkes_model(
    NUM_EVENT_TYPES=DEFAULT_NUM_EVENT_TYPES,
    DATA_PATH=DEFAULT_DATA_PATH,
    OUTPUT_PATH=DEFAULT_WEIGHTS_PATH,
    BATCH_SIZE=64,
    SEQ_LEN=50,
    EMBEDDING_DIM=16,
    HIDDEN_DIM=64,
    EPOCHS=30,
    LEARNING_RATE=1e-3,
    MAX_GRAD_NORM=1.0,
    TRAIN_FRAC=DEFAULT_TRAIN_FRAC,
    VAL_FRAC=DEFAULT_VAL_FRAC,
    nrows=None,
    device=None,
):
    device = device if device is not None else get_device()
    print(f"Using {device}")

    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f"LOBSTER message file not found: '{DATA_PATH}'")

    df_all = load_lobster_messages(DATA_PATH, nrows=nrows)
    train_start, train_end = get_split_bounds(
        len(df_all), split="train", train_frac=TRAIN_FRAC, val_frac=VAL_FRAC
    )
    val_start, val_end = get_split_bounds(
        len(df_all), split="val", train_frac=TRAIN_FRAC, val_frac=VAL_FRAC
    )

    df_train = df_all.iloc[train_start:train_end].reset_index(drop=True)
    df_val = df_all.iloc[val_start:val_end].reset_index(drop=True)

    train_dataset = LobsterHawkesDataset.from_dataframe(df_train, seq_len=SEQ_LEN, split="train")
    val_dataset = LobsterHawkesDataset.from_dataframe(df_val, seq_len=SEQ_LEN, split="val")

    if len(train_dataset) == 0:
        raise ValueError(
            f"Training split has {len(df_train)} rows, fewer than SEQ_LEN={SEQ_LEN}."
        )

    print(
        f"Chronological split -> train: {len(df_train)} rows ({len(train_dataset)} seqs), "
        f"val: {len(df_val)} rows ({len(val_dataset)} seqs), "
        f"test (held out): {len(df_all) - val_end} rows"
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=Hawkes_collate_fn
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=Hawkes_collate_fn)
        if len(val_dataset) > 0
        else None
    )

    model = NeuralHawkesModel(
        num_event_types=NUM_EVENT_TYPES,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
    ).to(device)

    criterion = HawkesLogLikelihoodLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_state = None
    last_train_loss = None
    last_val_loss = None

    print("--- TRAINING STARTS ---")
    for epoch in range(EPOCHS):
        model.train()
        total_epoch_loss = 0.0
        total_samples = 0

        for batch_idx, batch in enumerate(train_loader):
            time_deltas = batch["time_deltas"].to(device)
            event_types = batch["event_types"].to(device)
            mask = batch["mask"].to(device)

            optimizer.zero_grad()

            _, _, intensities, interval_intensities = model(event_types, time_deltas)
            loss = criterion(
                intensities,
                event_types,
                time_deltas,
                mask,
                interval_intensities=interval_intensities,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            batch_n = event_types.size(0)
            total_epoch_loss += loss.item() * batch_n
            total_samples += batch_n

            if batch_idx % 5 == 0:
                print(
                    f"Epoch [{epoch + 1}/{EPOCHS}] | Batch [{batch_idx}/{len(train_loader)}] "
                    f"| Train Loss (NLL): {loss.item():.4f}"
                )

        last_train_loss = total_epoch_loss / total_samples

        if val_loader is not None:
            last_val_loss = evaluate_nll(model, val_loader, criterion, device)
            print(
                f"==> End of Epoch {epoch + 1} | Train NLL: {last_train_loss:.4f} "
                f"| Val NLL: {last_val_loss:.4f}\n"
            )
            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"==> End of Epoch {epoch + 1} | Train NLL: {last_train_loss:.4f}\n")

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_val_loss = None

    out_dir = os.path.dirname(OUTPUT_PATH)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(best_state, OUTPUT_PATH)
    print(f"--- Training Complete. Saved weights to '{OUTPUT_PATH}' ---")

    return {
        "train_loss": last_train_loss,
        "val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "weights_path": OUTPUT_PATH,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train Neural Hawkes Process on LOBSTER data.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to LOBSTER message CSV.")
    parser.add_argument("--output", default=DEFAULT_WEIGHTS_PATH, help="Path to save model weights.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--seq-len", type=int, default=50, help="Sequence chunk length.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional cap on CSV rows read.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_hawkes_model(
        DATA_PATH=args.data,
        OUTPUT_PATH=args.output,
        EPOCHS=args.epochs,
        BATCH_SIZE=args.batch_size,
        SEQ_LEN=args.seq_len,
        LEARNING_RATE=args.lr,
        nrows=args.nrows,
    )
