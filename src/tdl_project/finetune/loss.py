import torch
import torch.nn.functional as F


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """Mean token NLL. Hard-label CE is Barron et al., arXiv:2610.31642, Eq. 6."""
    device_type = logits.device.type if logits.device.type in ("cpu", "cuda") else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        logits = logits.float()
        shifted_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_labels = shifted_labels.reshape(-1)
        # Ignored rows stay in the tensor so the compiled graph does not depend on how many tokens are real.
        token_loss = barron_cross_entropy(flat_logits, flat_labels.clamp(min=0))
        mask = flat_labels.ne(ignore_index).to(dtype=token_loss.dtype)
        return (token_loss * mask).sum() / mask.sum().clamp(min=1)


def barron_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-row hard-label CE. The target slot is a constant 0, so its gradient does not cancel."""
    targets = targets.unsqueeze(-1)
    shifted = (logits - logits.gather(-1, targets)).scatter(-1, targets, 0.0)
    margin = shifted.amax(dim=-1, keepdim=True)
    others = torch.exp(shifted - margin).scatter(-1, targets, 0.0)
    rest = others.sum(dim=-1)
    shift = margin.squeeze(-1)
    return shift + torch.log1p(rest + torch.expm1(-shift))
