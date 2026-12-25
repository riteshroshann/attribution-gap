"""Turn saved scores into verdicts on published claims, then count the flips. The analysis is the one in PREREG.md.

uv run python report.py runs/pilot-ioi-small.npz
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from claims import STUDIES
from power import sign_flip_p

CHEAP = ["attribution", "corrected"]
MARGIN = 0.10


def verdicts(scores, names, claims):
    """True or false for each claim. scores is [..., component], already averaged over prompts."""
    at = {name: i for i, name in enumerate(names)}
    size = np.abs(scores)
    rank = (-size).argsort(-1).argsort(-1)  # 0 is the largest
    out = []
    for component, kind, arg in claims:
        i = at[component]
        if kind == "top":
            out.append(rank[..., i] < arg)
        elif kind == "sign":
            out.append(np.sign(scores[..., i]) == arg)
        else:
            out.append(size[..., i] > size[..., at[arg]])
    return np.stack(out, -1)


def flips(c, claims, draws=1000, size=100, seed=0):
    """Flip rate per claim for each cheap method, and for exact patching against itself on disjoint prompts."""
    names = [(int(a), None if b < 0 else int(b)) for a, b in c["names"]]
    n, rng = len(c["exact"]), np.random.default_rng(seed)
    size = min(size, n // 2)
    order = np.stack([rng.permutation(n) for _ in range(draws)])
    a, b = order[:, :size], order[:, size : 2 * size]
    truth = verdicts(c["exact"][a].mean(1), names, claims)
    out = {m: (verdicts(c[m][a].mean(1), names, claims) != truth).mean(0) for m in CHEAP}
    out["floor"] = (verdicts(c["exact"][b].mean(1), names, claims) != truth).mean(0)
    out["agrees"] = verdicts(c["exact"].mean(0), names, claims)
    return out


def by_component(values, claims):
    """Average over each component's claims, so that a component with many claims counts once."""
    names = list(dict.fromkeys(c for c, _, _ in claims))
    return np.array([np.mean([v for v, claim in zip(values, claims, strict=True) if claim[0] == n]) for n in names])


def interval(x, draws=10_000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(x, size=(draws, len(x))).mean(1), [2.5, 97.5])


def holm(ps):
    order, out, worst = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out


def verdict(mean, high, p):
    """The decision rule from PREREG.md."""
    if p < 0.05 and mean >= MARGIN:
        return "supports the claim"
    return "against the claim" if high < MARGIN else "undecided"


def label(component):
    layer, head = component
    return f"MLP {layer}" if head is None else f"{layer}.{head}"


def figure(c, claims, path, title):
    """Each cheap method against exact patching, one dot per component. Published components are filled."""
    names = [(int(a), None if b < 0 else int(b)) for a, b in c["names"]]
    ours = np.array([n in {x for x, _, _ in claims} for n in names])
    x = c["exact"].mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.1), sharex=True, sharey=True)
    lim = 1.08 * max(np.abs(c[m].mean(0)).max() for m in ["exact", *CHEAP])
    for ax, m in zip(axes, CHEAP, strict=True):
        y = c[m].mean(0)
        ax.axline((0, 0), slope=1, color="#999999", lw=0.8)
        ax.scatter(x[~ours], y[~ours], s=14, facecolors="none", edgecolors="#999999", lw=0.8, label="other heads")
        ax.scatter(x[ours], y[ours], s=22, color="#2f5d8a", lw=0, label="in the published circuit")
        for i in np.argsort(-np.abs(y - x))[:5]:
            ax.annotate(label(names[i]), (x[i], y[i]), xytext=(5, -3), textcoords="offset points", fontsize=8)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="exact patching")
        ax.set_ylabel(f"{m} patching" if m == "attribution" else "with the second-order term")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(paths):
    excess, agree = {m: [] for m in CHEAP}, []
    for path in paths:
        c = dict(np.load(path))
        head = json.loads(str(c["head"]))
        claims = STUDIES[head["study"]]["claims"]
        f = flips(c, claims)
        agree.append(f["agrees"])
        print(f"\n{head['study']} ({head['part']}), {head['prompts']} prompts, clean metric {c['clean'].mean():.2f}")
        print("claim kind  claims  exact agrees with paper  flips: attribution  corrected  floor")
        for kind in dict.fromkeys(k for _, k, _ in claims):
            pick = np.array([k == kind for _, k, _ in claims])
            rates = [f[m][pick].mean() for m in [*CHEAP, "floor"]]
            print(
                f"{kind:10s}  {pick.sum():6d}  {f['agrees'][pick].mean():23.0%}  {rates[0]:18.1%}"
                f"  {rates[1]:9.1%}  {rates[2]:5.1%}"
            )
        for m in CHEAP:
            excess[m].append(by_component(f[m] - f["floor"], claims))
        worst = np.argsort(-(f["attribution"] - f["floor"]))[:6]
        print("most flipped by attribution patching (attribution, corrected, floor):")
        for i in worst:
            who, kind, arg = claims[i]
            arg = label(arg) if kind == "order" else f"{arg:+d}" if kind == "sign" else arg
            print(f"  {label(who):7s} {kind} {arg}: " + ", ".join(f"{f[m][i]:.0%}" for m in [*CHEAP, "floor"]))
        picture = Path(path).with_suffix(".png").name
        figure(c, claims, picture, f"{head['study']}, {head['part']}, {head['prompts']} prompts, logit difference")
        print("wrote", picture)
    print(f"\nexact patching agrees with {np.concatenate(agree).mean():.0%} of the published statements")
    pooled = {m: np.concatenate(v) for m, v in excess.items()}
    for (m, x), p in zip(pooled.items(), holm([sign_flip_p(x) for x in pooled.values()]), strict=True):
        low, high = interval(x)
        print(f"{m:11s} mean excess flips over {len(x)} components: {x.mean():+.3f} [{low:+.3f}, {high:+.3f}]", end="")
        print(f", corrected p = {p:.4f}, {verdict(x.mean(), high, p)}")


if __name__ == "__main__":
    main(sys.argv[1:]) if sys.argv[1:] else sys.exit(__doc__)
