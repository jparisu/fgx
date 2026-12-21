"use strict";

/* Hand-written content of fgx.coring (merged into its generated pages). */
FGX.page("src/coring", {
  lead: "The explanation engine of fgx. It expands a model and its reference data into the predictions of every row at every value to try, and pairs each prediction with a locality weight; PDP, m-PDP and l-PDP are the same weighted average with a different locality.",
});

FGX.page("src/coring/configuring", {
  lead: "The inputs of an explanation, and what they expand into: the model and its data, the features to study and their values, the virtual dataset of every row at every value, its grid and the model's predictions over it.",
});

FGX.page("src/coring/configuring/basing", {
  lead: "A model and its reference data, seen the same way whatever the task: the model's output is split into one named series per class, a single one for regression.",
});

FGX.page("src/coring/configuring/featuring", {
  lead: "One feature to study: the values to try, how a locality reads them, and how close two of its values are (kernel, period for cyclic features, smoothing for categories).",
});

FGX.page("src/coring/summarizing", {
  lead: "An explanation summed up along one studied feature, into the series a figure draws: the weighted curve, the ICE curves, a band around the curve and how much data backs each point.",
});
