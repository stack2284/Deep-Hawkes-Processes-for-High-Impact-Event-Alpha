import torch
import torch.nn as nn
import torch.nn.functional as F

from cell import CTLSTMCell


def get_device():
    """Select the best available torch device (mps -> cuda -> cpu)."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class NeuralHawkesModel(nn.Module):
    def __init__(self, num_event_types, embedding_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_event_types = num_event_types

        # Maps discrete event IDs (0..num_event_types-1) to dense vectors
        self.embedding = nn.Embedding(num_event_types, embedding_dim)
        # Continuous-time LSTM cell
        self.cell = CTLSTMCell(embedding_dim, hidden_dim)
        # Projects decayed hidden state to positive event intensities
        self.intensity_layer = nn.Linear(hidden_dim, num_event_types)

    def init_state(self, batch_size, device=None, dtype=None):
        """Return initial post-event state (c_post, o_post, decay_rate) before any events."""
        if device is None:
            device = self.intensity_layer.weight.device
        if dtype is None:
            dtype = self.intensity_layer.weight.dtype
        c_post = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        o_post = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        decay_rate = torch.ones(batch_size, self.hidden_dim, device=device, dtype=dtype)
        return c_post, o_post, decay_rate

    def predict_step(self, c_post, o_post, decay_rate, dt):
        """Predict causal event intensities at elapsed time dt after the previous event."""
        dt = dt.to(device=c_post.device, dtype=c_post.dtype)
        h_pre, c_pre = self.cell.decay(c_post, o_post, decay_rate, dt)
        intensities = F.softplus(self.intensity_layer(h_pre))
        return intensities, h_pre, c_pre

    def update_step(self, event_type, h_pre, c_pre):
        """Update post-event state after observing event_type [batch]."""
        if event_type.dim() == 2 and event_type.size(1) == 1:
            event_type = event_type.squeeze(1)
        x_t = self.embedding(event_type)
        return self.cell(x_t, h_pre, c_pre)

    def evaluate_interval_intensities(self, c_prev, o_prev, decay_prev, time_deltas, num_points=9):
        """Evaluate intensities on an evenly spaced grid over each interval [0, dt_t].

        Args:
            c_prev: [batch, seq_len, hidden_dim]
            o_prev: [batch, seq_len, hidden_dim]
            decay_prev: [batch, seq_len, hidden_dim]
            time_deltas: [batch, seq_len]
            num_points: Number of quadrature points in [0, 1] (>= 2).

        Returns:
            Tensor of shape [batch, seq_len, num_points, num_event_types].
        """
        if num_points < 2:
            raise ValueError("num_points must be at least 2")

        u = torch.linspace(
            0.0, 1.0, steps=num_points, device=time_deltas.device, dtype=time_deltas.dtype
        )
        tau = time_deltas.unsqueeze(-1).unsqueeze(-1) * u.view(1, 1, num_points, 1)
        h_tau, _ = self.cell.decay(
            c_prev.unsqueeze(2),
            o_prev.unsqueeze(2),
            decay_prev.unsqueeze(2),
            tau,
        )
        return F.softplus(self.intensity_layer(h_tau))

    def forward(self, event_types, time_deltas, num_integral_points=9):
        """Causal forward pass over a batch of event sequences.

        At each step t, intensities[:, t, :] and interval_intensities[:, t, :, :]
        depend strictly on history up to t-1 and time_deltas[:, t], before
        event_types[:, t] is fed into the cell.

        Args:
            event_types: [batch, seq_len] integer class IDs in 0..num_event_types-1
            time_deltas: [batch, seq_len] positive time gaps since previous event
            num_integral_points: Grid points per interval for trapezoidal integration

        Returns:
            (hidden_states, decay_rates, intensities, interval_intensities)
        """
        batch_size, seq_len = event_types.shape
        device = event_types.device
        dtype = self.intensity_layer.weight.dtype
        time_deltas = time_deltas.to(device=device, dtype=dtype)

        c_post, o_post, decay_rate = self.init_state(batch_size, device=device, dtype=dtype)
        x_seq = self.embedding(event_types)

        h_pre_list = []
        c_prev_list = []
        o_prev_list = []
        decay_prev_list = []

        for t in range(seq_len):
            dt_t = time_deltas[:, t].unsqueeze(1)

            c_prev_list.append(c_post)
            o_prev_list.append(o_post)
            decay_prev_list.append(decay_rate)

            h_pre, c_pre = self.cell.decay(c_post, o_post, decay_rate, dt_t)
            h_pre_list.append(h_pre)

            x_t = x_seq[:, t, :]
            _, c_post, o_post, decay_rate = self.cell(x_t, h_pre, c_pre)

        hidden_states = torch.stack(h_pre_list, dim=1)
        c_prev_all = torch.stack(c_prev_list, dim=1)
        o_prev_all = torch.stack(o_prev_list, dim=1)
        decay_prev_all = torch.stack(decay_prev_list, dim=1)

        intensities = F.softplus(self.intensity_layer(hidden_states))
        interval_intensities = self.evaluate_interval_intensities(
            c_prev_all,
            o_prev_all,
            decay_prev_all,
            time_deltas,
            num_points=num_integral_points,
        )
        return hidden_states, decay_prev_all, intensities, interval_intensities


def test():
    batch_size = 8
    seq_len = 20
    num_events = 5
    embedding_dim = 16
    hidden_dim = 32

    model = NeuralHawkesModel(
        num_event_types=num_events,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
    )
    mock_events = torch.randint(0, num_events, (batch_size, seq_len))
    mock_times = torch.rand(batch_size, seq_len) * 0.1 + 1e-4

    h_out, decay_out, intensity_out, interval_out = model(mock_events, mock_times)

    assert h_out.shape == (batch_size, seq_len, hidden_dim)
    assert decay_out.shape == (batch_size, seq_len, hidden_dim)
    assert intensity_out.shape == (batch_size, seq_len, num_events)
    assert interval_out.shape == (batch_size, seq_len, 9, num_events)
    assert torch.allclose(interval_out[:, :, -1, :], intensity_out, atol=1e-6)

    print(f"Hidden States Shape:        {h_out.shape}")
    print(f"Decay Rates Shape:          {decay_out.shape}")
    print(f"Intensities Shape:          {intensity_out.shape}")
    print(f"Interval Intensities Shape: {interval_out.shape}")


if __name__ == "__main__":
    test()
