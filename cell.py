import torch
import torch.nn as nn
import torch.nn.functional as F


class CTLSTMCell(nn.Module):
    """Continuous-Time LSTM cell.

    Decays hidden memory exponentially between asynchronous event timestamps
    and updates the post-event cell state when a new event arrives.
    """

    def __init__(self, input_size, hidden_state):
        super().__init__()
        self.input_size = input_size
        self.hidden_state = hidden_state

        # Gates: input, forget, output, cell candidate
        self.lstm_weights = nn.Linear(input_size + hidden_state, 4 * hidden_state)

        # Decay gate computes positive exponential decay rate delta
        self.decay_weight = nn.Linear(input_size + hidden_state, hidden_state)

    def decay(self, c_post, o_post, decay_rate, dt):
        """Decay post-event cell state forward by elapsed time dt.

        Args:
            c_post: Post-event cell state [..., hidden_state]
            o_post: Post-event output gate [..., hidden_state]
            decay_rate: Positive decay rate [..., hidden_state]
            dt: Non-negative elapsed time broadcastable to c_post (e.g. [..., 1])

        Returns:
            (h_decayed, c_decayed)
        """
        c_decayed = c_post * torch.exp(-decay_rate * dt)
        h_decayed = o_post * torch.tanh(c_decayed)
        return h_decayed, c_decayed

    def forward(self, x, h_pre, c_pre):
        """Update cell state upon observing event embedding x at pre-event state (h_pre, c_pre).

        Args:
            x: Event embedding at time t_i [batch, input_size]
            h_pre: Decayed hidden state just before event t_i [batch, hidden_state]
            c_pre: Decayed cell state just before event t_i [batch, hidden_state]

        Returns:
            (h_post, c_post, o_post, decay_rate)
        """
        combined = torch.cat([x, h_pre], dim=1)
        decay_rate = F.softplus(self.decay_weight(combined))

        gates = self.lstm_weights(combined)
        i_gate, f_gate, o_gate, z_gate = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        o = torch.sigmoid(o_gate)
        z = torch.tanh(z_gate)

        c_post = f * c_pre + i * z
        h_post = o * torch.tanh(c_post)

        return h_post, c_post, o, decay_rate


def test():
    batch_size = 4
    input_size = 16
    hidden_size = 32

    cell = CTLSTMCell(input_size, hidden_size)

    x_mock = torch.randn(batch_size, input_size)
    dt_mock = torch.tensor([[0.001], [0.5], [2.1], [0.0001]])
    c_post = torch.randn(batch_size, hidden_size)
    o_post = torch.sigmoid(torch.randn(batch_size, hidden_size))
    decay_prev = F.softplus(torch.randn(batch_size, hidden_size))

    h_pre, c_pre = cell.decay(c_post, o_post, decay_prev, dt_mock)
    h_out, c_out, o_out, decay_out = cell(x_mock, h_pre, c_pre)

    assert h_out.shape == (batch_size, hidden_size)
    assert c_out.shape == (batch_size, hidden_size)
    assert o_out.shape == (batch_size, hidden_size)
    assert decay_out.shape == (batch_size, hidden_size)
    assert (decay_out > 0).all()

    print(f"Hidden State Output Shape: {h_out.shape}")
    print(f"Cell State Output Shape:   {c_out.shape}")
    print(f"Decay Rate Output Shape:   {decay_out.shape}")
    print(f"Sample Decay Rate (Min/Max): {decay_out.min().item():.4f} / {decay_out.max().item():.4f}")


if __name__ == "__main__":
    test()
