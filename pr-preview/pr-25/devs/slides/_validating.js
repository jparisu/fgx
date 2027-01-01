"use strict";

/* Hand-written content of fgx._validating (merged into its generated pages). */
FGX.page("src/_validating", {
  lead: "Checks how well nearby rows explain a model. It holds rows out, explains each one from the other rows, weighted by how close they are, and compares the answer with what the model really predicts there.",
});

FGX.page("src/_validating/reporting", {
  lead: "The result of one validation run: every held-out row with its explanation, the model's own answer and two simple baselines, and the metrics that compare them.",
});

FGX.page("src/_validating/resulting", {
  lead: "Several validation results together, to filter them and read one metric across settings as a table.",
});
