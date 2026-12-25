# attribution-gap

A test of whether the errors in attribution patching change what a circuit paper concludes, and not only its scores.

## The question

Activation patching swaps one component's activation and measures the effect. Attribution patching estimates the same effect from one gradient, far more cheaply. The estimate is known to be wrong in places. What matters to a reader is whether the wrong places would have changed the claim.

The plan is to fix a list of published claims in advance, score each with both methods, and count flips above the rate at which exact patching disagrees with itself.

## Status

No code yet. No results yet. The order of work is: read the closest prior work and write PRIOR.md, commit a preregistration (PREREG.md), then write code and tests. What is new here, if anything, is left open until PRIOR.md supports it.

Built with help from AI coding tools.

Engineered by Ritesh Roshan. MIT licence.
