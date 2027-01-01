"use strict";

/* Home, the explanation flow, and the intro of the Library page. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "",
    title: "fgx for developers",
    kicker: "fgx",
    lead: "The developer documentation of fgx: what each part of the code and the repository does, why it exists and how the parts fit together, from the maths up to the web app.",
    main:
      "<p>fgx explains how a model's prediction responds to one feature. It draws the PDP, ICE curves, the binned m-PDP " +
      "and the kernel-based l-PDP, which averages only realistic points.</p>" +
      `<img src="${ui.assetUrl("docs/images/example_bike_sharing.png")}" alt="PDP, m-PDP and l-PDP of three bike-sharing features" class="hero">`,
    childrenTitle: "Start here",
    sections: [
      {
        title: "How to read these pages",
        html:
          "<ul>" +
          "<li><b>← →</b> previous / next page · <b>↑</b> parent · <b>↓</b> first page inside · <b>t</b> tree · <b>/</b> search.</li>" +
          "<li>Every Library page starts with its graph. Hover or click a box or an arrow: its details show in the panel on the right. " +
          "<b>+</b> looks inside a part, <b>−</b> closes it, <b>↗</b> opens its page. The small namespace above each name links to its parents; the underlined name is the page you are on.</li>" +
          "<li>Library pages come from the code: the description is the docstring, the API table lists the public names. They are always up to date.</li>" +
          "</ul>",
      },
    ],
  });

  /* ---------------- the explanation flow ---------------- */

  const STEPS = [
    {
      title: "Data and model",
      where: "datasetting",
      text: "A dataset and a fitted model. <code>DatasetPipeline</code> loads a bundled dataset, splits it and fits a model built by <code>SklearnModelBuilder</code>. Any function that maps a DataFrame to predictions works too.",
      pages: ["src/datasetting/DatasetPipeline", "src/datasetting/modeling/SklearnModelBuilder"],
    },
    {
      title: "Base configuration",
      where: "coring.configuring.basing",
      text: "The prediction function and the reference data, in one object: <code>RegressionBaseConfiguration</code>, or <code>ClassificationBaseConfiguration</code> for class probabilities.",
      pages: ["src/coring/configuring/basing/RegressionBaseConfiguration", "src/coring/configuring/basing/ClassificationBaseConfiguration"],
    },
    {
      title: "What to study",
      where: "coring.configuring.featuring",
      text: "One <code>FeatureConfiguration</code> per studied feature: the feature and the values to try.",
      pages: ["src/coring/configuring/featuring/FeatureConfiguration"],
    },
    {
      title: "Localities",
      where: "coring.configuring.localiting · mathing.localiting",
      text: "One <code>LocalityConfiguration</code> per name: how close a point of the studied features is to a real row, with a kernel or with bins. <code>default_localities</code> gives the three of PDP, m-PDP and l-PDP.",
      pages: ["src/coring/configuring/localiting/LocalityConfiguration", "src/mathing/localiting"],
    },
    {
      title: "The grid",
      where: "coring.configuring",
      text: "<code>ExplanationConfiguration</code> joins the three into a virtual dataset: every reference row with every value to try. A <code>Grid</code> indexes it, one axis per feature plus <code>\"dataset_index\"</code>.",
      pages: ["src/coring/configuring/ExplanationConfiguration", "src/mathing/dataholding/Grid"],
    },
    {
      title: "Predictions and weights",
      where: "coring",
      text: "<code>ExplanationContext</code> runs the model on the virtual dataset once and computes the weights of each locality, both as a <code>HyperPlane</code> over the grid.",
      pages: ["src/coring/ExplanationContext", "src/mathing/dataholding/HyperPlane"],
    },
    {
      title: "Explanation",
      where: "coring · explaining.summarizing",
      text: "<code>FGXplanation</code> bundles the predictions and the weights of one locality; <code>ExplanationSummary</code> turns them into weighted means and spreads over the studied features, and <code>ExplanationSummary1D</code> into the curves of one feature.",
      pages: ["src/coring/FGXplanation", "src/explaining/summarizing/ExplanationSummary", "src/explaining/summarizing/ExplanationSummary1D"],
    },
    {
      title: "Figure",
      where: "explaining · visualizing",
      text: "Each technique name is one layer of one locality: <code>[\"l-ICE\", \"l-PDP\"]</code> draws the l-ICE curves under the l-PDP. <code>Canvas</code> draws the layers of one feature on one figure; <code>ExplanationGridPlot</code> crosses rows of techniques with features in a grid that shares its axes, one canvas per cell, and <code>from_default</code> builds one context per feature. <code>visualizing</code> draws with matplotlib or plotly.",
      pages: ["src/explaining/layering", "src/explaining/canvasing/Canvas", "src/explaining/gridding/ExplanationGridPlot", "src/visualizing"],
    },
  ];

  FGX.add({
    id: "flow",
    title: "How an explanation is made",
    kicker: "overview",
    lead: "The path from a dataset and a fitted model to a figure, in eight steps. Each step names the classes that do it and links to their pages.",
    mainTitle: "Steps",
    mount: (el) => FGX.widgets.flowStepper(el, STEPS),
    sections: [
      {
        title: "The same flow in code",
        open: true,
        html: () =>
          ui.code(
            `import fgx

# 1. Data and model
dataset = fgx.BikeSharingDatasetAsset()
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = fgx.DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()

# 2. Base configuration
base = pipeline.base_configuration()

# 3 to 7. One explanation per feature, with the default localities, and 8. the figure
plot = fgx.ExplanationGridPlot.from_default(
    base, ["temp", "hum", "mnth"], cyclic_features={"mnth": 12}
)
plot.save("bike_sharing.png")`,
            { file: "README.md" }
          ),
      },
      {
        title: "Shortcuts",
        html:
          "<ul><li>" + ui.slide("src/_applying", "<code>_applying</code>") + " runs the whole flow from one <code>ApplicationConfiguration</code>; the web app calls it.</li>" +
          "<li>" + ui.slide("src/_commanding", "<code>_commanding</code>") + " exposes it as <code>fgx plot</code>.</li></ul>",
      },
    ],
  });

  /* ---------------- library intro ---------------- */

  FGX.page("src", {
    title: "Library",
    kicker: "src/fgx",
    lead: "The fgx package: the code that turns a fitted model and its data into PDP, ICE, m-PDP and l-PDP explanations and their figures. It is built in layers, from the maths at the bottom to the one-call entry points at the top.",
    main:
      "<p>Modules are layered: a module only imports the ones below it. <code>mathing</code> and <code>utilizing</code> are the foundations; " +
      "<code>explaining</code>, <code>_applying</code> and <code>_commanding</code> are the entry points.</p>",
  });
})();
