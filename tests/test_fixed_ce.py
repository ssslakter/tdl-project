import math

import torch
import torch.nn.functional as F

from tdl_project.finetune.loss import barron_cross_entropy, causal_lm_loss


def test_confident_target_keeps_a_gradient() -> None:
    logits = torch.tensor([[9.0, -9.0, -9.0]], requires_grad=True)
    loss = barron_cross_entropy(logits, torch.tensor([0]))
    loss.backward()

    expected = math.log1p(2 * math.exp(-18))
    assert abs(float(loss.detach()) - expected) < 1e-12
    assert abs(float(logits.grad[0, 0]) + expected) < 1e-12
    assert abs(float(logits.grad.sum())) < 1e-7
    standard = F.cross_entropy(logits.detach(), torch.tensor([0]))
    assert float(standard) == 0.0


def test_ordinary_logits_match_cross_entropy() -> None:
    torch.manual_seed(0)
    logits = torch.randn(5, 11)
    targets = torch.randint(0, 11, (5,))
    got = barron_cross_entropy(logits, targets)
    reference = F.cross_entropy(logits.double(), targets, reduction="none")
    assert torch.allclose(got, reference.float(), rtol=1e-5, atol=1e-6)


def test_causal_shift_ignores_the_last_logit() -> None:
    logits = torch.tensor([[[9.0, -9.0, -9.0], [4.0, 4.0, 4.0]]])
    labels = torch.tensor([[7, 0]])
    loss = causal_lm_loss(logits, labels)
    expected = barron_cross_entropy(logits[:, 0], torch.tensor([0]))
    assert torch.allclose(loss, expected)


if __name__ == "__main__":
    test_confident_target_keeps_a_gradient()
    test_ordinary_logits_match_cross_entropy()
    test_causal_shift_ignores_the_last_logit()
    print("ok")
