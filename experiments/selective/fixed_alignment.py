from pathlib import Path

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from engine import Engine
from language_grid import CHECKS, ROOT, corpus
from projection import jacobian
from tasks import Row
from tdl_project.data.io import write_jsonl


def main() -> None:
    engine = Engine("4B", cap=13)
    engine.batch = 4
    rows, probes, _ = corpus()
    tests = [engine.encode(r, "explanation", lang) for r in probes for lang in (False, True)]
    batches = [[engine.encode(r, "explanation", r["shift"]) for r in rows[i : i + 32]] for i in (0, 32, 64)]
    output: list[Row] = []
    torch.set_float32_matmul_precision("highest")

    for seed in range(3):
        for run in ("mixed-i0-a0", "entk-i2-a1", "entk-i10-a1", "entk-i50-a1"):
            for step in CHECKS:
                folder = ROOT / "4B" / f"{run}-r0-s{seed}" / f"step-{step}"
                engine.reset(seed, False)
                state = load_file(folder / "adapter/adapter_model.safetensors")
                set_peft_model_state_dict(engine.model, state)
                loaded = get_peft_model_state_dict(engine.model)
                if set(loaded) != set(state) or any(
                    not torch.equal(p.cpu(), state[k]) for k, p in loaded.items()
                ):
                    raise ValueError(folder)
                engine.model.eval()
                pairs = jacobian(engine, tests)
                contrast = (pairs[1::2] - pairs[::2]).mean(0)
                contrast /= contrast.norm()
                del pairs
                for index, batch in enumerate(batches):
                    g = jacobian(engine, batch)
                    gram = sum(part.double() @ part.double().T for part in g.split(65536, dim=1))
                    values, u = torch.linalg.eigh(gram)
                    keep = values > values[-1] * 1e-6
                    coeff = u[:, keep].T @ (g @ contrast).double()
                    mass = (coeff.square() / values[keep]).sort(descending=True).values
                    if not torch.isfinite(mass).all() or mass.sum() > 1.001:
                        raise ValueError(folder)
                    output.append(
                        dict(
                            seed=seed,
                            run=run,
                            step=step,
                            batch=index,
                            top=float(mass[0]),
                            total=float(mass.sum()),
                            top5=float(mass[:5].sum()),
                            rank=len(mass),
                        )
                    )
                    del g
                print(folder, output[-1])
                target = Path(ROOT / "fixed4.jsonl")
                write_jsonl(target.with_suffix(".tmp"), output)
                target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    main()
