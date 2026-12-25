"""The published statements under test, fixed before any run. A component is (layer, head), or (layer, None) for an MLP.

Each claim is (component, kind, argument):
  top    argument K: among the K largest by absolute effect. K is the size of the published circuit.
  sign   argument +1 or -1: +1 if the component helps the answer, so that corrupting it lowers the metric.
  order  argument other: has a larger absolute effect than the other component.
"""

# Wang et al. 2022, Figure 2: the 26 heads of the IOI circuit in GPT-2 small, by class.
IOI = {
    "name mover": [(9, 9), (9, 6), (10, 0)],
    "negative name mover": [(10, 7), (11, 10)],
    "backup name mover": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
    "s-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (6, 9), (5, 8), (5, 9)],
    "duplicate token": [(0, 1), (3, 0), (0, 10)],
    "previous token": [(2, 2), (4, 11)],
}
IOI_HEADS = [h for group in IOI.values() for h in group]

# Hanna et al. 2023, section 3.2: MLPs 8 to 11 and seven heads. The heads contribute "more weakly than the MLPs do".
GT_HEADS = [(9, 1), (8, 11), (8, 8), (7, 10), (6, 9), (5, 5), (5, 1)]
GT_MLPS = [(layer, None) for layer in (8, 9, 10, 11)]

# Merullo et al. 2023, sections 3 and 4.1: IOI in GPT-2 medium. 32 heads pass their 2% threshold.
MEDIUM_MOVERS = [(15, 14), (16, 15), (17, 4), (18, 5), (19, 15)]
MEDIUM_NEGATIVE = (19, 1)

STUDIES = {
    "ioi-small": dict(
        model="gpt2",
        task="ioi",
        mlps=False,  # the source paper ranks heads only
        claims=[(h, "top", 26) for h in IOI_HEADS]
        + [(h, "sign", +1) for h in IOI["name mover"]]
        + [(h, "sign", -1) for h in IOI["negative name mover"]],
    ),
    "greater-small": dict(
        model="gpt2",
        task="greater",
        mlps=True,
        claims=[(c, "top", 11) for c in GT_MLPS + GT_HEADS] + [(m, "order", h) for m in GT_MLPS for h in GT_HEADS],
    ),
    "ioi-medium": dict(
        model="gpt2-medium",
        task="ioi",
        mlps=False,
        claims=[(h, "top", 32) for h in [*MEDIUM_MOVERS, MEDIUM_NEGATIVE]]
        + [(h, "sign", +1) for h in MEDIUM_MOVERS]
        + [(MEDIUM_NEGATIVE, "sign", -1)],
    ),
}
