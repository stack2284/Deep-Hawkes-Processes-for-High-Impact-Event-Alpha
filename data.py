import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

MESSAGE_COLS = ['Time', 'Type', 'OrderID', 'Size', 'Price', 'Direction']
ORDERBOOK_TOP_COLS = ['AskP1', 'AskS1', 'BidP1', 'BidS1']

NUM_EVENT_TYPES = 5
EVENT_BID_ADD = 0      # Type == 1, Direction == 1  (new buy limit order)
EVENT_ASK_ADD = 1      # Type == 1, Direction == -1 (new sell limit order)
EVENT_CANCEL = 2       # Type in (2, 3) or other (cancel / delete / halt)
EVENT_BUY_EXEC = 3     # Type in (4, 5), Direction == -1 (executes resting sell limit -> buyer-initiated)
EVENT_SELL_EXEC = 4    # Type in (4, 5), Direction == 1  (executes resting buy limit -> seller-initiated)

DEFAULT_TRAIN_FRAC = 0.70
DEFAULT_VAL_FRAC = 0.15


def map_lobster_events(event_types, directions):
    """Map LOBSTER (Type, Direction) arrays into class IDs in {0, 1, 2, 3, 4}.

    Per LOBSTER spec:
      - Type 1, Direction  1 -> 0 (Bid limit submission)
      - Type 1, Direction -1 -> 1 (Ask limit submission)
      - Type 2/3 or other    -> 2 (Cancel / delete / other)
      - Type 4/5, Direction -1 -> 3 (Buyer-initiated execution against resting sell limit)
      - Type 4/5, Direction  1 -> 4 (Seller-initiated execution against resting buy limit)
    """
    types_arr = np.asarray(event_types)
    dirs_arr = np.asarray(directions)
    mapped = np.full(len(types_arr), EVENT_CANCEL, dtype=np.int64)

    is_add = types_arr == 1
    mapped[is_add & (dirs_arr == 1)] = EVENT_BID_ADD
    mapped[is_add & (dirs_arr == -1)] = EVENT_ASK_ADD

    is_exec = (types_arr == 4) | (types_arr == 5)
    mapped[is_exec & (dirs_arr == -1)] = EVENT_BUY_EXEC
    mapped[is_exec & (dirs_arr == 1)] = EVENT_SELL_EXEC

    return mapped


def get_split_bounds(num_rows, split="all", train_frac=DEFAULT_TRAIN_FRAC, val_frac=DEFAULT_VAL_FRAC):
    """Return chronological (start_idx, end_idx) bounds for a requested split."""
    if not (0.0 < train_frac < 1.0) or not (0.0 <= val_frac < 1.0) or (train_frac + val_frac >= 1.0):
        raise ValueError(f"Invalid split fractions: train_frac={train_frac}, val_frac={val_frac}")

    train_end = int(round(num_rows * train_frac))
    val_end = int(round(num_rows * (train_frac + val_frac)))

    if split == "train":
        return 0, train_end
    if split == "val":
        return train_end, val_end
    if split == "test":
        return val_end, num_rows
    if split == "all":
        return 0, num_rows
    raise ValueError(f"Unknown split '{split}'. Expected one of 'train', 'val', 'test', 'all'.")


def load_lobster_messages(message_path, cols=None, nrows=None, eps=1e-9):
    """Load a LOBSTER message CSV with clipped TimeDelta and MappedType columns."""
    cols = list(cols) if cols is not None else MESSAGE_COLS
    df = pd.read_csv(message_path, header=None, names=cols, nrows=nrows)

    time_deltas = df['Time'].diff().fillna(0.0).to_numpy(dtype=np.float64)
    df['TimeDelta'] = np.clip(time_deltas, a_min=eps, a_max=None)
    df['MappedType'] = map_lobster_events(df['Type'].to_numpy(), df['Direction'].to_numpy())
    return df


def load_lobster_orderbook(orderbook_path, cols=None, nrows=None):
    """Load Level-1 top-of-book columns [0, 1, 2, 3] from a LOBSTER orderbook CSV."""
    cols = list(cols) if cols is not None else ORDERBOOK_TOP_COLS
    df_ob = pd.read_csv(orderbook_path, header=None, usecols=[0, 1, 2, 3], nrows=nrows)
    df_ob.columns = cols
    df_ob['OBI'] = (df_ob['BidS1'] - df_ob['AskS1']) / (df_ob['BidS1'] + df_ob['AskS1'] + 1e-9)
    return df_ob


def load_lobster_split(
    message_path,
    orderbook_path=None,
    split="all",
    train_frac=DEFAULT_TRAIN_FRAC,
    val_frac=DEFAULT_VAL_FRAC,
    nrows=None,
    eps=1e-9,
):
    """Load LOBSTER message (and optional orderbook) DataFrames sliced to a chronological split."""
    df_msg = load_lobster_messages(message_path, nrows=nrows, eps=eps)
    start, end = get_split_bounds(len(df_msg), split=split, train_frac=train_frac, val_frac=val_frac)
    df_msg_split = df_msg.iloc[start:end].reset_index(drop=True)

    if orderbook_path is None:
        return df_msg_split

    df_ob = load_lobster_orderbook(orderbook_path, nrows=nrows)
    if len(df_ob) != len(df_msg):
        raise ValueError(
            f"Message rows ({len(df_msg)}) and orderbook rows ({len(df_ob)}) do not match."
        )
    df_ob_split = df_ob.iloc[start:end].reset_index(drop=True)
    return df_msg_split, df_ob_split


class LobsterHawkesDataset(Dataset):
    def __init__(
        self,
        message_csv_path=None,
        seq_len=100,
        split="all",
        train_frac=DEFAULT_TRAIN_FRAC,
        val_frac=DEFAULT_VAL_FRAC,
        nrows=None,
        df=None,
    ):
        """Parse a LOBSTER message file (or preloaded DataFrame) into fixed-length sequences."""
        self.seq_len = seq_len
        self.split = split

        if df is None:
            if message_csv_path is None:
                raise ValueError("Provide either message_csv_path or df.")
            df = load_lobster_split(
                message_csv_path,
                split=split,
                train_frac=train_frac,
                val_frac=val_frac,
                nrows=nrows,
            )

        self.data = self._chunk_dataframe(df)

    @classmethod
    def from_dataframe(cls, df, seq_len=100, split="custom"):
        return cls(seq_len=seq_len, split=split, df=df)

    def _chunk_dataframe(self, df):
        time_deltas = df['TimeDelta'].to_numpy(dtype=np.float32)
        event_types = df['MappedType'].to_numpy(dtype=np.int64)

        num_chunks = len(df) // self.seq_len
        dataset = []
        for i in range(num_chunks):
            startind = i * self.seq_len
            endind = startind + self.seq_len
            dataset.append({
                'time_deltas': torch.tensor(time_deltas[startind:endind], dtype=torch.float32),
                'event_types': torch.tensor(event_types[startind:endind], dtype=torch.long),
            })

        return dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


def Hawkes_collate_fn(batch):
    time_deltas = torch.stack([item['time_deltas'] for item in batch])
    event_types = torch.stack([item['event_types'] for item in batch])
    mask = torch.ones_like(event_types, dtype=torch.bool)

    return {
        'time_deltas': time_deltas,
        'event_types': event_types,
        'mask': mask,
    }


def Test():
    files = glob.glob("Dataset/*message*.csv")
    if not files:
        print("No LOBSTER message CSV found under Dataset/.")
        return

    sample_file = files[0]
    dataset = LobsterHawkesDataset(sample_file, seq_len=50, split="train", nrows=1000)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=Hawkes_collate_fn)
    batch = next(iter(dataloader))

    assert batch['event_types'].min().item() >= 0
    assert batch['event_types'].max().item() < NUM_EVENT_TYPES
    assert (batch['time_deltas'] > 0).all()

    print(f"Batch Time Deltas: {batch['time_deltas'].shape}")
    print(f"Batch Event Types: {batch['event_types'].shape}")
    print(f"Mean Time Delta:   {batch['time_deltas'].mean().item():.6f} seconds")


if __name__ == "__main__":
    Test()
