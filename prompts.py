"""Clean and corrupted prompts for each task. PILOT and MAIN share no template and no name or noun."""

import numpy as np
import torch

# {a} and {b} are the two names, {s} is the one repeated. The answer is the other one.
IOI = {
    "main": dict(
        templates=[
            "When {a} and {b} went to the store, {s} gave a drink to",
            "Then, {a} and {b} had a long argument, and afterwards {s} said to",
            "After {a} and {b} went to the park, {s} gave a kiss to",
            "While {a} and {b} were working at the office, {s} handed the keys to",
        ],
        names="Mary John Tom James Dan Martin Amy Scott Kelly Mark Laura Kevin Sarah Paul Alice Peter Anna Simon Jack "
        "Adam Kate Ryan Rachel Eric Lisa Jason",
    ),
    "pilot": dict(
        templates=[
            "Last week {a} and {b} visited the museum, and {s} showed a painting to",
            "Because {a} and {b} missed the train, {s} offered a ride to",
        ],
        names="Michael Robert David Richard Joseph Thomas Charles Daniel Matthew Steven Andrew Jennifer Jessica Emily "
        "Rebecca Susan",
    ),
}
NOUNS = {
    "main": "war siege drought strike famine campaign treaty voyage reign project expedition dispute festival trial "
    "occupation blockade",
    "pilot": "conflict tour alliance boycott",
}


def ioi(part, count, tok, rng):
    """Logit difference between the right and the repeated name. Corrupted prompts use three fresh names (ABC)."""
    spec, batches = IOI[part], []
    names = spec["names"].split()
    word = {n: tok(" " + n)["input_ids"] for n in names}
    assert all(len(ids) == 1 for ids in word.values()), "every name must be one token, or positions would shift"
    each = count // (2 * len(spec["templates"]))
    for template in spec["templates"]:
        for first in (True, False):  # the repeated name comes first in half of the prompts
            clean, corrupt, right, wrong = [], [], [], []
            for _ in range(each):
                io, s, x, y, z = rng.permutation(names)[:5]
                a, b = (s, io) if first else (io, s)
                clean.append(template.format(a=a, b=b, s=s))
                corrupt.append(template.format(a=x, b=y, s=z))
                right.append(word[io][0])
                wrong.append(word[s][0])
            row, right, wrong = torch.arange(each), torch.tensor(right), torch.tensor(wrong)

            def metric(logits, row=row, right=right, wrong=wrong):
                return logits[row, right] - logits[row, wrong]

            batches.append((ids(tok, clean), ids(tok, corrupt), metric))
    return batches


def greater(part, count, tok, rng):
    """Probability of years after the start year minus the rest. The corrupted start year ends in 01."""
    digits = [f"{i:02d}" for i in range(100)]
    years = torch.tensor([tok(d)["input_ids"][0] for d in digits])
    assert len(set(years.tolist())) == 100
    by_length = {}
    while sum(map(len, by_length.values())) < count:
        noun, century, yy = rng.choice(NOUNS[part].split()), rng.integers(11, 18), int(rng.integers(2, 99))
        text = f"The {noun} lasted from the year {century}{{}} to the year {century}"
        clean, corrupt = (tok(text.format(x))["input_ids"] for x in (digits[yy], "01"))
        split = tok(f" {century}")["input_ids"] + [int(years[yy])]
        # Some years are one token in GPT-2. Those prompts are skipped, as in the source paper.
        if tok(f" {century}{digits[yy]}")["input_ids"] == split and len(clean) == len(corrupt):
            by_length.setdefault(len(clean), []).append((clean, corrupt, yy))
    batches = []
    for rows in by_length.values():
        clean, corrupt, yy = zip(*rows, strict=True)
        after = torch.arange(100)[None] > torch.tensor(yy)[:, None]

        def metric(logits, after=after):
            p = logits.softmax(-1)[:, years]
            return (p * after.to(p.device)).sum(-1) - (p * ~after.to(p.device)).sum(-1)

        batches.append((torch.tensor(clean), torch.tensor(corrupt), metric))
    return batches


def ids(tok, texts):
    rows = [tok(t)["input_ids"] for t in texts]
    assert len({len(r) for r in rows}) == 1, "a batch must have one length"
    return torch.tensor(rows)


def make(task, part, count, tok, seed):
    """Batches of (clean ids, corrupted ids, metric)."""
    return {"ioi": ioi, "greater": greater}[task](part, count, tok, np.random.default_rng(seed))
