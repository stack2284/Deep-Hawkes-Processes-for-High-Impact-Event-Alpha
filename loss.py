import torch
import torch.nn as nn


class HawkesLogLikelihoodLoss(nn.Module):
    """Negative log-likelihood for a Neural Hawkes Process."""

    def __init__(self, eps=1e-9):
        super().__init__()
        self.eps = eps

    def forward(self, intensities, event_types, time_deltas, mask, interval_intensities=None):
        """Compute average negative log-likelihood per valid event.

        Args:
            intensities: [batch, seq_len, num_event_types] causal pre-event intensities lambda(t_i^-).
            event_types: [batch, seq_len] observed event class indices.
            time_deltas: [batch, seq_len] inter-event time gaps dt_i.
            mask: [batch, seq_len] boolean or 0/1 mask for valid events.
            interval_intensities: Optional [batch, seq_len, num_points, num_event_types]
                intensities evaluated on an evenly spaced grid over [0, dt_i] for
                composite trapezoidal integration. If None, uses endpoint intensities.
        """
        mask_f = mask.to(dtype=intensities.dtype)
        time_deltas = time_deltas.to(dtype=intensities.dtype)

        # Part 1: Log-intensity of the observed event at t_i^-
        event_types_expanded = event_types.unsqueeze(2)
        true_event_intensities = intensities.gather(dim=2, index=event_types_expanded).squeeze(2)
        event_ll = torch.log(true_event_intensities + self.eps) * mask_f

        # Part 2: Integral of total intensity over (t_{i-1}, t_i]
        if interval_intensities is not None:
            total_grid = interval_intensities.sum(dim=-1)
            num_points = total_grid.shape[2]
            if num_points < 2:
                avg_total_intensity = total_grid.mean(dim=2)
            else:
                weights = torch.ones(num_points, device=total_grid.device, dtype=total_grid.dtype)
                weights[0] = 0.5
                weights[-1] = 0.5
                weights = weights / (num_points - 1)
                avg_total_intensity = (total_grid * weights).sum(dim=2)
        else:
            avg_total_intensity = intensities.sum(dim=2)

        integral_penalty = (avg_total_intensity * time_deltas) * mask_f

        # Part 3: Average negative log-likelihood over valid events
        log_likelihood = event_ll - integral_penalty
        num_valid_events = mask_f.sum()
        loss = -log_likelihood.sum() / (num_valid_events + self.eps)
        return loss


def test():
    batch_size = 16
    seq_len = 25
    num_event_types = 5
    num_points = 9

    criterion = HawkesLogLikelihoodLoss()
    mock_interval = torch.rand(batch_size, seq_len, num_points, num_event_types) + 0.1
    mock_intensities = mock_interval[:, :, -1, :]
    mock_events = torch.randint(0, num_event_types, (batch_size, seq_len))
    mock_time_deltas = torch.rand(batch_size, seq_len) * 0.05 + 1e-4
    mock_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mock_mask[:, -5:] = False

    loss = criterion(mock_intensities, mock_events, mock_time_deltas, mock_mask, mock_interval)
    exploding_loss = criterion(
        mock_intensities * 1000,
        mock_events,
        mock_time_deltas,
        mock_mask,
        mock_interval * 1000,
    )
    assert exploding_loss.item() > loss.item()

    print(f"NLL Loss: {loss.item():.4f}")
    print(f"Loss with Higher Intensities: {exploding_loss.item():.4f}")


if __name__ == "__main__":
    test()
