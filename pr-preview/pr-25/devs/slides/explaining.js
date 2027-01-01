"use strict";

/* Hand-written content of fgx.explaining (merged into its generated pages). */
(function () {
  const ui = FGX.ui;

  FGX.page("src/explaining", {
    lead: "Where explanations become figures. The names of a few techniques (<code>\"l-ICE\"</code>, <code>\"l-PDP\"</code>, …) are enough to draw one feature, or the standard grid of techniques against features with shared axes; the explanation, each figure and each piece stay in reach to draw your own.",
    main:
      "<p>An explanation becomes a figure in four steps, each in its own submodule, and each imports only the steps before it: " +
      ui.slide("src/explaining/summarizing", "<code>summarizing</code>") + " → " +
      ui.slide("src/explaining/layering", "<code>layering</code>") + " → " +
      ui.slide("src/explaining/canvasing", "<code>canvasing</code>") + " → " +
      ui.slide("src/explaining/gridding", "<code>gridding</code>") +
      ". Every piece is drawn on a " + ui.slide("src/visualizing/elementing/paneling", "<code>visualizing</code> panel") +
      ", which picks matplotlib or plotly.</p>",
  });

  FGX.page("src/explaining/summarizing", {
    lead: "The statistics a figure draws from an explanation: the weighted mean, the ICE curves, a band around the mean and how much data backs each point. They come over all the studied features at once, or as curves along a single one.",
  });

  FGX.page("src/explaining/layering", {
    lead: "The pieces an explanation figure is made of: ICE curves, the mean, the band around it, the data, the class probabilities and the feature distribution. Each layer draws one locality of one feature on a panel, and a registry names the standard ones, so a name is enough.",
    main:
      "<p>A standard name is one layer for one locality: the prefix picks the locality (none: <code>uniform</code>, <code>m-</code>: <code>marginal</code>, <code>l-</code>: <code>kernel</code>) " +
      "and the rest the piece. A layer made by hand takes any locality of the context and its own params: <code>IceLayer(\"kernel\", {\"alpha\": 0.3})</code>.</p>",
    sections: [
      {
        title: "Standard names",
        open: true,
        html: () =>
          ui.table(
            ["Locality", "ICE curves", "Mean", "Band"],
            [
              ["<code>uniform</code>", "<code>ICE</code>", "<code>PDP</code>", "<code>PDP-std</code>"],
              ["<code>marginal</code>", "<code>m-ICE</code>", "<code>m-PDP</code>", "<code>m-PDP-std</code>"],
              ["<code>kernel</code>", "<code>l-ICE</code>", "<code>l-PDP</code>", "<code>l-PDP-std</code>"],
            ]
          ) +
          "<p>Data and classes: <code>raw</code> (the prediction of every row), <code>PDP-class</code> and <code>l-PDP-class</code> (stacked class probabilities), " +
          "<code>class-dist</code> (feature density per class), <code>class-violin</code> and <code>class-box</code> (class probabilities per category), " +
          "<code>distribution</code> (the feature histogram).</p>",
      },
    ],
  });

  FGX.page("src/explaining/canvasing", {
    lead: "One explanation figure: the layers of one feature, drawn in order, from names as short as <code>\"l-PDP\"</code>. It makes a figure of its own, or draws into your matplotlib axes or a cell of your plotly figure; its context gives the explanation itself.",
    sections: [
      {
        title: "Drawing into your own figure",
        html: () =>
          ui.code(
            `canvas = Canvas(context, ["l-PDP-std", "l-ICE", "l-PDP"])

canvas.figure()                         # a new figure
canvas.draw(ax)                         # matplotlib axes of your own
canvas.draw(fig, row=1, col=2)          # a cell of a plotly make_subplots figure
canvas.context().generate("kernel")     # the FGXplanation of the l-PDP`
          ),
      },
    ],
  });

  FGX.page("src/explaining/gridding", {
    lead: "The standard figure of fgx: rows of techniques crossed with features or datasets, with every axis shared. It builds the canvas of each cell, puts the feature distribution under each column and lays out the labels, the legend and the titles.",
  });

  FGX.page("src/explaining/_surfacing", {
    lead: "Shows the whole distribution of the predictions at each value of a feature, not only its mean, as a ridgeline in three dimensions.",
  });
})();
