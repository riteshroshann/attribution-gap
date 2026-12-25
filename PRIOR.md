# Prior work

Searched on 2026-12-25: arXiv (every abstract with "attribution patching", newest first), OpenReview (attribution patching error, circuit claims, circuit stability, prompt resampling), Semantic Scholar. Anything marked "part read" was not read to the end.

**The original claim is partly taken.** "Attribution patching errors are large enough to change circuits" has been shown for head rankings. What is left is the stated conclusion of a published circuit, counted against a fair noise floor.

## The closest papers

**When Attribution Patching Lies** ([2606.09899](https://arxiv.org/abs/2606.09899), NeurIPS 2026). Main text read. The error splits into a second-order term, which one Hessian-vector product gives, and a cubic remainder. Tested on five model families from 124M to 9B parameters. The part that matters here: on GPT-2 IOI, attribution patching recovers 95% of the top 20 heads and the corrected version recovers all (section 4.5, Table 17). Head 4.11 ranks 7th by exact patching and 27th by attribution patching on 50 prompts (appendix G.7). *Left open:* how often exact patching would lose the same heads on a fresh draw of prompts, and whether any sentence in the IOI paper changes. A detail to handle with care: they call 4.11 a duplicate token head, while Figure 2 of the IOI paper lists it as a previous token head.

**Correcting Attribution Patching with a Few Exact Measurements** ([2610.27393](https://arxiv.org/abs/2610.27393)). Introduction read. Errors share a sign within a prompt and recur across prompts, so a few exact measurements correct the rest. Up to 26% less error on one prompt, 75 to 79% less on average effects for factual completion. *Left open:* it measures error in scores, not in conclusions.

**CircuitPERTURB** ([2612.20402](https://arxiv.org/abs/2612.20402)). Opening and data tables read. It asks whether a claim such as "head 9.9 matters more than MLP 9" survives a change in the mix of prompts. Attribution patching was wrong on 57% of checkable cases for a 7B model, and averaging exact patching over the prompt set was wrong too (Extended Data Table 5). *Left open:* the truth there is a different traffic mix, so the gradient error is mixed with the shift in prompts. The claims are pairs built for the study, not the conclusions of the source papers.

**AtP\*** ([2403.00745](https://arxiv.org/abs/2403.00745)). Opening read. Two causes of false negatives, attention saturation and cancellation, and a fix for each. *Left open:* evaluated by the cost of finding the top nodes, not by published claims.

**Attribution Patching Outperforms Automated Circuit Discovery** ([2310.10348](https://arxiv.org/abs/2310.10348)). Opening read. Better AUC for recovering known circuits than ACDC. *Left open:* AUC averages over all edges and can hide a flip on the few that a paper talks about.

## Papers that set the noise floor

[The Curse of Multiple Mediators](https://arxiv.org/abs/2606.27510) (NeurIPS 2026, opening read) argues that exact patching itself mixes a component's effect with its interactions. So "exact" here means exact for the usual activation patching quantity and no more. Two workshop papers study variance in circuit discovery and were read as abstracts only: [Demystifying Variance in Circuit Discovery](https://openreview.net/forum?id=oPmRcjTip0) and [Mechanistic Interpretability as Statistical Estimation](https://openreview.net/forum?id=UbOAXViKsU).

## Sources of the claims under test

[Wang et al. 2022](https://arxiv.org/abs/2211.00593), Figure 2 and section 3 (IOI, GPT-2 small). [Hanna et al. 2023](https://arxiv.org/abs/2305.00586), section 3.2 and Figure 4 (greater-than, GPT-2 small). [Merullo et al. 2023](https://arxiv.org/abs/2310.08744), sections 3 and 4.1 (IOI, GPT-2 medium). All three found their circuits with path patching, which is a different intervention. The study therefore records whether exact activation patching agrees with the paper at all.

## The sentence

> Nobody has shown how often attribution patching reverses a conclusion stated in a published circuit paper, beyond how often exact patching reverses it against itself on a fresh draw of prompts.

Change from the first version: the claim was about circuits in general. It is now about a fixed list of published statements, with the resampling floor as the bar.
