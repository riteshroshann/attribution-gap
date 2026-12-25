# attribution-gap

A count of how often a cheap approximation reverses what a published circuit paper says.

## The question

To find which parts of a language model do a job, people swap one part's activation at a time and watch the answer change. That is exact activation patching, and it is slow. Attribution patching replaces it with one gradient. The scores are known to be off. What matters to a reader is whether the sentence in the paper would change, and whether it changes more often than it would with a new draw of prompts.

## Quick start

```
git clone https://github.com/riteshroshann/attribution-gap
cd attribution-gap
uv sync
uv run python report.py runs/pilot-ioi-small.npz
uv run pytest -q
```

This reads saved scores and downloads nothing. `uv run python attribution_gap.py pilot` makes them again, in about ten minutes on a laptop CPU.

## How it works

Every component gets a dial that slides its output from the clean prompt to a corrupted one. Turning one dial all the way is exact patching. The slope at zero is attribution patching. Adding the curvature is the corrected version. Each published statement is then true or false under each method.

## Status

Pilot only, on prompts the main study excludes. The main study has not been run.

| Indirect object circuit, GPT-2 small, 100 pilot prompts | flips |
|---|---|
| attribution patching, 26 "in the top 26" statements | 14.9% |
| the same with the second-order term | 5.2% |
| exact patching against itself on new prompts | 5.9% |

![Each method against exact patching](pilot-ioi-small.png)

The average excess is +0.09 with an interval from -0.02 to +0.22, so the pilot does not settle anything.

## What would prove this wrong

If the interval for the average excess ends below 0.10 on all 43 components, the claim is wrong. PREREG.md has the rule.

## What it will not show

The papers used path patching, a different intervention. GPT-2 is one family.

## Files

`claims.py` is the fixed list of statements. `attribution_gap.py` scores, `report.py` counts. The second-order term comes from [2606.09899](https://arxiv.org/abs/2606.09899), which first showed that attribution patching misplaces head 4.11. PRIOR.md has the rest.

Built with help from AI coding tools.

Engineered by Ritesh Roshan. MIT licence.
