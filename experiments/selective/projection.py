import torch
from torch import Tensor, nn
from torch.nn.utils import parameters_to_vector

from engine import Encoded, Engine
from tasks import Row


def gradients(engine: Engine, data: list[Encoded]) -> Tensor:
    matrices: dict[int, Tensor] = {}
    params = {id(p) for p in engine.params}

    def capture(layer: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        x = inputs[0].detach().float().reshape(len(data), -1, layer.in_features)

        def backward(dy: Tensor) -> None:
            dy = dy.detach().float().reshape(len(data), -1, layer.out_features)
            matrices[id(layer.weight)] = torch.bmm(dy.transpose(1, 2), x).flatten(1)

        output.register_hook(backward)

    handles = [
        m.register_forward_hook(capture)
        for m in engine.model.modules()
        if isinstance(m, nn.Linear) and id(m.weight) in params
    ]
    try:
        engine.model.zero_grad(set_to_none=True)
        (-engine.losses(data).sum()).backward()
        result = torch.cat([matrices[id(p)] for p in engine.params], dim=1)
        if not torch.allclose(
            result.sum(0), parameters_to_vector([p.grad for p in engine.params]), atol=1e-4, rtol=2e-3
        ):
            raise RuntimeError("Per-example gradients disagree with backward")
        return result
    finally:
        for handle in handles:
            handle.remove()
        engine.model.zero_grad(set_to_none=True)


def jacobian(engine: Engine, data: list[Encoded]) -> Tensor:
    n = min(8, engine.batch)
    return torch.cat([gradients(engine, data[i : i + n]) for i in range(0, len(data), n)])


def kernel(engine: Engine, fixed: list[Encoded]) -> Tensor:
    g = jacobian(engine, fixed)
    return (g @ g.T).double().cpu()


def directions(
    engine: Engine,
    method: str,
    window: list[Encoded],
    probes: list[Encoded],
    generator: torch.Generator,
) -> tuple[Tensor, Row]:
    info: Row = {}
    if method == "random":
        basis = torch.randn((1, sum(p.numel() for p in engine.params)), generator=generator, device="cuda")
        basis /= basis.norm()
    else:
        pairs = jacobian(engine, probes)
        contrast = (pairs[1::2] - pairs[::2]).mean(0)
        if method == "paired90":
            differences = pairs[1::2] - pairs[::2]
            values, vectors = torch.linalg.eigh((differences @ differences.T).double())
            mass = values.flip(0).clamp_min(0).cumsum(0)
            rank = int((mass < 0.9 * mass[-1]).sum()) + 1
            modes = differences.T @ vectors[:, -rank:].float()
            basis = torch.linalg.qr(modes, mode="reduced").Q.T
            info.update(rank=rank, alignment=((basis @ contrast) / contrast.norm()).tolist())
        elif method == "protected":
            clean = pairs[::2]
            gram = clean @ clean.T
            ridge = 0.01 * gram.diag().mean()
            weights = torch.linalg.solve(
                gram + ridge * torch.eye(len(clean), device=gram.device), clean @ contrast
            )
            residual = contrast - weights @ clean
            basis = (residual / residual.norm()).unsqueeze(0)
            info.update(alignment=[float(basis[0] @ contrast / contrast.norm())])
        elif method == "direct":
            basis = (contrast / contrast.norm()).unsqueeze(0)
        else:
            g = jacobian(engine, window)
            values, vectors = torch.linalg.eigh((g @ g.T).double())
            keep = values > values[-1] * 1e-6
            candidates = vectors[:, keep].T.float() @ g
            candidates /= candidates.norm(dim=1, keepdim=True)
            scores = (candidates @ contrast).abs() / contrast.norm()
            if method.startswith("rk") and method[2:].isdigit():
                k = min(int(method[2:]), candidates.shape[0])
                idx = torch.randperm(candidates.shape[0], generator=generator, device=candidates.device)[:k]
            else:
                k = int(method[1:]) if method.startswith("k") and method[1:].isdigit() else 1
                k = min(k, candidates.shape[0])
                ranking = scores * values[keep].sqrt() if method == "weighted" else scores
                idx = ranking.topk(k).indices
            basis = torch.linalg.qr(candidates[idx].T, mode="reduced").Q.T
            info.update(spectrum=values.tolist(), alignment=scores[idx].tolist())
    return basis, info


def project(engine: Engine, initial: Tensor, basis: Tensor, strength: float = 1.0) -> Row:
    weights = parameters_to_vector(engine.params).detach()
    delta = weights - initial
    removed = ((basis @ delta) @ basis) * strength
    updated = weights - removed
    if not torch.isfinite(updated).all():
        raise ValueError("Nonfinite projection")
    with torch.no_grad():
        for p, chunk in zip(engine.params, updated.split([p.numel() for p in engine.params]), strict=True):
            p.copy_(chunk.view_as(p))
    return {"removed_norm": removed.norm().item(), "delta_norm": delta.norm().item()}


def intervene(
    engine: Engine,
    method: str,
    initial: Tensor,
    window: list[Encoded],
    probes: list[Encoded],
    generator: torch.Generator,
) -> Row:
    basis, info = directions(engine, method, window, probes, generator)
    return {**info, **project(engine, initial, basis)}
