"""Score every component of a circuit three ways on the same prompts: exact patching, its gradient, and one more term.

Everything here is one function M(t). t has one dial per component. At t = 0 the model runs on the clean prompt. At
t_h = 1 the output of component h is replaced by what it was on the corrupted prompt. Then, for component h,

  exact       M(0) - M(e_h)                   one forward pass per component
  attribution -dM/dt_h at 0                   one backward pass for all of them
  corrected   -dM/dt_h - (1/2) d2M/dt_h2      one more backward pass per component

A positive score means that the component helps the answer.

uv run python attribution_gap.py pilot                  IOI on GPT-2 small, 100 pilot prompts
uv run python attribution_gap.py main ioi-small         one preregistered study, 400 prompts
"""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from claims import STUDIES
from prompts import make

HERE = Path(__file__).parent
SEED = 0
METHODS = ["exact", "attribution", "corrected"]


def exact(M, n, prompts):
    """scores[prompt, component] by moving one dial at a time from 0 to 1."""
    with torch.no_grad():
        base = M(torch.zeros(prompts, n))
        out = []
        for h in range(n):
            t = torch.zeros(prompts, n)
            t[:, h] = 1
            out.append(base - M(t))
    return torch.stack(out, 1)


def taylor(M, n, prompts, second=True):
    """(attribution, corrected), both [prompt, component]. The second is None if not asked for."""
    t = torch.zeros(prompts, n, requires_grad=True)
    # Prompts do not interact, so the gradient of the sum is each prompt's own gradient.
    (slope,) = torch.autograd.grad(M(t).sum(), t, create_graph=second)
    if not second:
        return -slope.detach(), None
    curve = [torch.autograd.grad(slope[:, h].sum(), t, retain_graph=True)[0][:, h] for h in range(n)]
    return -slope.detach(), -(slope.detach() + torch.stack(curve, 1) / 2)


class Patched:
    """GPT-2 with a dial on every attention head, and on every MLP if asked."""

    def __init__(self, model, mlps):
        self.model, self.blocks = model, model.transformer.h
        self.heads = model.config.n_head
        self.names = [(layer, h) for layer in range(len(self.blocks)) for h in range(self.heads)]
        self.names += [(layer, None) for layer in range(len(self.blocks))] if mlps else []

    def outputs(self, ids):
        """What every head and MLP writes, before the output projection for heads."""
        z, m = [], []
        hooks = [b.attn.c_proj.register_forward_pre_hook(lambda _m, x: z.append(x[0].detach())) for b in self.blocks]
        hooks += [b.mlp.register_forward_hook(lambda _m, _x, y: m.append(y.detach())) for b in self.blocks]
        try:
            with torch.no_grad():
                self.model(ids, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return z, m

    def dials(self, clean, corrupt, metric):
        """M(t) for one batch of prompts with equal length."""
        (z0, m0), (z1, m1) = self.outputs(clean), self.outputs(corrupt)
        dz, dm = [b - a for a, b in zip(z0, z1, strict=True)], [b - a for a, b in zip(m0, m1, strict=True)]
        layers, heads = len(self.blocks), self.heads

        def M(t):
            t = t.to(clean.device)

            def head_hook(layer):
                def hook(_module, inputs):
                    dial = t[:, layer * heads : (layer + 1) * heads, None]
                    shift = dz[layer].unflatten(-1, (heads, -1)) * dial[:, None]
                    return (inputs[0] + shift.flatten(-2),)

                return hook

            def mlp_hook(layer):
                return lambda _m, _x, y: y + dm[layer] * t[:, layers * heads + layer, None, None]

            hooks = [b.attn.c_proj.register_forward_pre_hook(head_hook(i)) for i, b in enumerate(self.blocks)]
            if len(self.names) > layers * heads:
                hooks += [b.mlp.register_forward_hook(mlp_hook(i)) for i, b in enumerate(self.blocks)]
            try:
                return metric(self.model(clean, use_cache=False).logits[:, -1])
            finally:
                for hook in hooks:
                    hook.remove()

        return M


def score_all(patched, batches):
    """Every method on every prompt. Returns {method: [prompt, component]} and the clean metric."""
    parts = {m: [] for m in METHODS} | {"clean": []}
    for clean, corrupt, metric in batches:
        M, n = patched.dials(clean, corrupt, metric), len(patched.names)
        with torch.no_grad():
            parts["clean"].append(M(torch.zeros(len(clean), n)))
        parts["exact"].append(exact(M, n, len(clean)))
        first, second = taylor(M, n, len(clean))
        parts["attribution"].append(first)
        parts["corrected"].append(second)
    return {k: torch.cat(v).cpu().numpy() for k, v in parts.items()}


def run(study, part, count):
    from huggingface_hub import model_info
    from transformers import AutoTokenizer, GPT2LMHeadModel

    began, spec = time.time(), STUDIES[study]
    revision = model_info(spec["model"]).sha
    tok = AutoTokenizer.from_pretrained(spec["model"], revision=revision)
    # Fused attention kernels have no second derivative, so the plain one is used for all three methods.
    model = GPT2LMHeadModel.from_pretrained(spec["model"], revision=revision, attn_implementation="eager")
    model = model.eval().requires_grad_(False).to("cuda" if torch.cuda.is_available() else "cpu")
    patched = Patched(model, spec["mlps"])
    batches = [(a.to(model.device), b.to(model.device), f) for a, b, f in make(spec["task"], part, count, tok, SEED)]
    scores = score_all(patched, batches)
    head = dict(
        study=study,
        part=part,
        model=spec["model"],
        revision=revision,
        prompts=len(scores["clean"]),
        seed=SEED,
        device=model.device.type,
        seconds=round(time.time() - began),
        versions={p: version(p) for p in ("torch", "transformers", "numpy")},
    )
    path = HERE / "runs" / f"{part}-{study}.npz"
    path.parent.mkdir(exist_ok=True)
    names = np.array([[layer, -1 if h is None else h] for layer, h in patched.names])
    np.savez_compressed(path, head=json.dumps(head), names=names, **{k: v.astype("f4") for k, v in scores.items()})
    print(json.dumps(head, indent=1))
    print("wrote", path.relative_to(HERE))


if __name__ == "__main__":
    if sys.argv[1:] == ["pilot"]:
        run("ioi-small", "pilot", 100)
    elif len(sys.argv) == 3 and sys.argv[1] == "main" and sys.argv[2] in STUDIES:
        run(sys.argv[2], "main", 400)
    else:
        sys.exit(__doc__)
