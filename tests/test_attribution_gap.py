import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from attribution_gap import Patched, exact, score_all, taylor
from claims import IOI_HEADS, STUDIES
from power import sign_flip_p
from prompts import IOI, NOUNS, make
from report import by_component, flips, holm, verdict, verdicts


def close(a, b, tol=1e-5):
    return torch.allclose(a, b, atol=tol, rtol=0)


def test_all_methods_agree_on_a_linear_toy():
    w = torch.randn(4, 6, generator=torch.manual_seed(0))
    M = lambda t: (w * t).sum(1) + 3  # noqa: E731
    # The slope is constant, so its own gradient does not exist and only the first order can be asked for.
    truth, (first, _) = exact(M, 6, 4), taylor(M, 6, 4, second=False)
    assert close(truth, first)


def test_second_order_is_exact_on_a_quadratic_toy():
    g = torch.manual_seed(1)
    w, q = torch.randn(4, 6, generator=g), torch.randn(4, 6, 6, generator=g)
    M = lambda t: (w * t).sum(1) + torch.einsum("bi,bij,bj->b", t, q, t)  # noqa: E731
    truth, (first, second) = exact(M, 6, 4), taylor(M, 6, 4)
    assert close(truth, second)
    assert not close(truth, first, 0.05)


class ToyTokenizer:
    """One token per word. Four-digit years are two tokens."""

    def __init__(self):
        self.seen = {}

    def __call__(self, text):
        words = []
        for w in text.replace(",", " ,").split():
            words += [w[:2], w[2:]] if w.isdigit() and len(w) == 4 else [w]
        return {"input_ids": [self.seen.setdefault(w, len(self.seen)) for w in words]}


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=400, n_positions=32, n_embd=16, n_layer=2, n_head=2, attn_implementation="eager")
    return GPT2LMHeadModel(config).double().eval().requires_grad_(False)


@pytest.mark.parametrize("task,mlps", [("ioi", False), ("greater", True)])
def test_exact_patching_matches_patching_by_hand(tiny, task, mlps):
    clean, corrupt, metric = make(task, "main", 16, ToyTokenizer(), 0)[0]
    patched = Patched(tiny, mlps)
    scores = exact(patched.dials(clean, corrupt, metric), len(patched.names), len(clean))
    z, m = patched.outputs(corrupt)
    for i, (layer, head) in enumerate(patched.names):

        def swap_head(_m, x, layer=layer, head=head):
            y = x[0].clone()
            y[..., head * 8 : (head + 1) * 8] = z[layer][..., head * 8 : (head + 1) * 8]
            return (y,)

        block = tiny.transformer.h[layer]
        if head is None:
            hook = block.mlp.register_forward_hook(lambda _m, _x, _y, layer=layer: m[layer])
        else:
            hook = block.attn.c_proj.register_forward_pre_hook(swap_head)
        with torch.no_grad():
            hurt = metric(tiny(clean).logits[:, -1])
        hook.remove()
        with torch.no_grad():
            assert close(scores[:, i].double(), metric(tiny(clean).logits[:, -1]) - hurt, 1e-6)


def test_gradients_match_finite_differences(tiny):
    clean, corrupt, metric = make("ioi", "main", 16, ToyTokenizer(), 0)[0]
    patched, step = Patched(tiny, False), 1e-2
    M, n, b = patched.dials(clean, corrupt, metric), len(patched.names), len(clean)
    first, second = taylor(M, n, b)
    for h in range(n):
        e = torch.zeros(b, n)
        e[:, h] = step
        with torch.no_grad():
            up, mid, down = M(e), M(0 * e), M(-e)
        slope, curve = (up - down) / (2 * step), (up - 2 * mid + down) / step**2
        assert close(first[:, h].double(), -slope, 1e-3)
        assert close(second[:, h].double(), -(slope + curve / 2), 2e-3)


def test_same_prompt_twice_scores_zero(tiny):
    clean, _, metric = make("ioi", "main", 16, ToyTokenizer(), 0)[0]
    scores = score_all(Patched(tiny, False), [(clean, clean, metric)])
    assert all(np.allclose(scores[m], 0) for m in ("exact", "attribution", "corrected"))


def test_pilot_and_main_prompts_share_nothing():
    assert not set(IOI["pilot"]["names"].split()) & set(IOI["main"]["names"].split())
    assert not set(IOI["pilot"]["templates"]) & set(IOI["main"]["templates"])
    assert not set(NOUNS["pilot"].split()) & set(NOUNS["main"].split())


def test_the_claim_list_is_the_one_registered():
    components = [len({c for c, _, _ in s["claims"]}) for s in STUDIES.values()]
    assert components == [26, 11, 6] and len(set(IOI_HEADS)) == 26


def test_verdicts_by_hand():
    names, scores = [(0, 0), (0, 1), (1, None)], np.array([3.0, -5.0, 1.0])
    claims = [
        ((0, 0), "top", 2),
        ((1, None), "top", 2),
        ((0, 1), "sign", -1),
        ((0, 0), "order", (0, 1)),
        ((0, 0), "order", (1, None)),
    ]
    assert verdicts(scores, names, claims).tolist() == [True, False, True, False, True]


def fake(attribution, n=200):
    exact = np.array([5.0, 3.0, 1.0]) + np.random.default_rng(0).normal(0, 0.1, (n, 3))
    names = np.array([[0, 0], [0, 1], [1, 0]])
    return dict(exact=exact, corrected=exact, attribution=exact * attribution, names=names)


def test_flips_are_zero_when_methods_agree_and_one_when_a_sign_is_wrong():
    claims = [((0, 0), "sign", 1), ((0, 1), "sign", 1)]
    same, turned = flips(fake(1.0), claims, 50), flips(fake(np.array([-1, 1, 1])), claims, 50)
    assert same["attribution"].tolist() == [0, 0] and same["floor"].tolist() == [0, 0]
    assert turned["attribution"].tolist() == [1, 0] and turned["corrected"].tolist() == [0, 0]


def test_the_floor_sees_a_claim_on_the_edge():
    c = fake(1.0)
    noise = np.random.default_rng(1).normal(0, 1, (200, 3))
    c["exact"] = c["corrected"] = noise - noise.mean(0)  # the true effect is zero, so the sign is a coin toss
    assert 0.4 < flips(c, [((0, 0), "sign", 1)], 500, size=20)["floor"][0] < 0.7


def test_components_with_many_claims_count_once():
    claims = [((0, 0), "top", 1), ((0, 0), "sign", 1), ((0, 1), "top", 1)]
    assert by_component([1, 0, 1], claims).tolist() == [0.5, 1]


def test_statistics():
    assert sign_flip_p(np.ones(20)) < 0.01 and sign_flip_p([1, -1, 1, -1]) == 1
    assert np.allclose(holm([0.01, 0.04]), [0.02, 0.04])
    assert verdict(0.2, 0.3, 0.01).startswith("supports")
    assert verdict(0.0, 0.05, 0.5).startswith("against")
    assert verdict(0.05, 0.2, 0.2) == "undecided"
