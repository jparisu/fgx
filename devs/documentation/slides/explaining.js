"use strict";

/* Hand-written content of fgx.explaining (merged into its generated pages). */
FGX.page("src/explaining", {
  lead: "Where explanations become figures. Given a model's context, it works out which explanation each panel needs, computes it once and draws it, so one call gives a complete figure of techniques against features.",
});

FGX.page("src/explaining/binding", {
  lead: "Says what the rows and columns of a figure stand for (techniques, features or datasets), so any two of them can be crossed and each cell knows what to draw.",
});

FGX.page("src/explaining/summarizing", {
  lead: "The statistics a figure draws from an explanation: the weighted mean, the ICE curves, a band around the mean and how much data backs each point. They come over all the studied features at once, or as curves along a single one.",
});

FGX.page("src/explaining/surfacing", {
  lead: "Shows the whole distribution of the predictions at each value of a feature, not only its mean, as a ridgeline in three dimensions.",
});

FGX.page("src/explaining/techniquing", {
  lead: "The ways to draw one explanation: PDP, m-PDP, l-PDP and their class versions. Each technique says which weights it needs and how it looks, and a registry finds it by name.",
});
