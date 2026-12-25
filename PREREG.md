# Preregistration

Written 2026-12-25, before any patching was run. Later changes go under Deviations with a date. The text above that section is not edited.

**Claim.** Attribution patching reverses conclusions stated in published circuit papers more often than exact activation patching reverses them against itself when the prompts are drawn again.

**The number that would prove it wrong.** The mean excess flip rate over components has a 95% interval that ends below 0.10.

**The claims.** `claims.py` holds the full list, with sources: 43 components from three published circuits on GPT-2 small and medium. Each claim is one of three kinds. *Top*: the component is among the K largest by absolute effect, where K is the size of the published circuit. *Sign*: patching it hurts or helps the answer. *Order*: it matters more than another named component. The list is fixed before the run.

**Methods compared.** Exact activation patching, attribution patching, and attribution patching with the second-order term. All three use the same prompts, the same corrupted prompts and the same metric, at every position at once.

**Flip.** A claim's verdict is true or false for a method on a set of 100 prompts. The method flips the claim if its verdict differs from exact patching on the same 100 prompts.

**Floor.** The same comparison between exact patching on two disjoint sets of 100 prompts.

**Main metric.** For each component, the flip rate over 1,000 draws minus the floor over the same draws, averaged over that component's claims. The effect is the mean over components. This is hard on the claim, because the floor contains noise from two draws and the method comparison from one.

**Prompts.** 400 per task, from the templates and names marked MAIN in `prompts.py`. The pilot uses the templates and names marked PILOT, which share nothing with MAIN and are never pooled with it.

**Sample size.** `power.py` simulates the test. With 45 components, a mean excess of 0.10 is found with power 0.96 and one of 0.05 with power 0.56. More prompts do not help much. More published claims do.

**Test.** Two-sided sign-flip test over components. Interval: 95% bootstrap over components. Holm correction over the two methods.

**Decision.** Supported if the corrected p is below 0.05 and the mean excess is at least 0.10. Against the claim if the interval ends below 0.10. Otherwise undecided. The corrected version is reported next to it: if it removes the excess, the cause is curvature.

**Models.** GPT-2 small and medium are one family. No general statement is made until a circuit from a second family is added, and the list for it will be fixed before it is run.

**Exclusions.** Prompts the model gets wrong are kept, as in the source papers. A claim that exact patching contradicts on all MAIN prompts stays in the main count and is also reported on its own.

**Strongest boring explanation.** Claims near a cut-off flip under any noise. The floor measures that directly. The second one is that top-K verdicts are easy to flip while signs are not, so the three kinds are also reported apart.

**Kill rule.** Stop if exact patching agrees with fewer than half of the published statements on MAIN prompts, because then the study would be testing a mismatch between interventions and not the gradient.

**My prediction:**

## Deviations

**2026-12-25, after the pilot and before any MAIN run.** Nothing in the plan is changed. Two facts from the pilot are recorded here because they bear on it. The pilot has 100 prompts, so its flip rates come from sets of 50 and not 100, which makes its floor higher than the main study's will be. And exact patching disagreed with 7 of the 31 IOI statements, including the sign of head 9.6. The kill rule asks for fewer than half agreeing, so it was not triggered.
