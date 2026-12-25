# Lab notebook

## 2026-12-25

Set up the repo. Read the prior work, fixed the claim list, wrote the preregistration and committed both before running anything. Then the code, 13 tests, and one pilot.

**Pilot, not a finding.** IOI on GPT-2 small, 100 prompts from templates and names that the main study never uses. `runs/pilot-ioi-small.npz`, read by `report.py`.

- Exact patching agrees with 24 of 31 published statements. It leaves 9.0, 10.1, 10.2, 11.9, 5.8 and 2.2 out of the top 26 and gives head 9.6 the opposite sign. The paper used path patching, so a mismatch is expected and is not evidence against the paper.
- Attribution patching flips 14.9% of the top-26 statements. Exact patching against itself flips 5.9%. With the second-order term it is 5.2%.
- Nearly all of the excess is three early heads: 0.1, 0.10 and 4.11. The largest error is on 5.5, which is 2nd by exact patching (0.84) and 18th by attribution patching (0.10). Its top-26 statement survives, because 18th is still in. A top-10 rule would have dropped it.
- No sign flips from attribution patching.
- Mean excess over 26 heads: +0.090, interval -0.017 to +0.218. That is undecided, on a fifth of the planned claims.

Head 4.11 repeats what 2606.09899 reports (7th to 27th there, 11th to 31st here). It is their result first.

**Cost of the full experiment.** The pilot took 552 seconds on this laptop's CPU, with other jobs running. IOI on GPT-2 small at 400 prompts: about 37 minutes. Greater-than, with 156 components: about 40 minutes. IOI on GPT-2 medium has 384 heads and about three times the compute per pass: about 5 hours, and a 1.5 GB download. Total about 6.5 hours, no paid calls.

**Ideas that failed.**
- The first claim list had eight heads for greater-than. Head 6.1 belongs to a later variant of the task (Hanna et al., the part on generalisation) and not to the circuit, so it was removed before the list was committed.
- PyTorch's fused attention has no second derivative on every backend. All three methods use the plain kernel, so that the comparison is about the method and not the kernel.

**Hostile review.** The three strongest objections.
1. *The papers used path patching, so you are testing statements nobody made about activation patching.* Fair. The comparison is between exact and approximate versions of one intervention, and agreement with the paper is reported next to it. A path patching version is an issue.
2. *Top-26 is an arbitrary cut and flips are about ties.* The cut is the published circuit's size. The floor measures ties. A sweep over K is an issue.
3. *43 components from one model family is a small sample.* Yes. Power is 0.96 only for an excess of 0.10. A circuit from a second family is an issue and is needed before any general sentence.
