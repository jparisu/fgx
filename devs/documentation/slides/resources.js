"use strict";

/* Resources: resources/, the paper notebook. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "resources",
    title: "Resources",
    kicker: "resources/",
    lead: "The notebook that reproduces the l-PDP paper: it trains the models, explains them and draws the eleven figures. With the pinned package versions it redraws the published figures pixel for pixel.",
    main:
      "<p>The notebook has an imports cell, a constants cell, then one cell per dataset and one per figure. " +
      "It trains the models, explains them and saves each figure as <code>paper_figures/&lt;name&gt;.png</code>. " +
      "With the pinned versions it redraws the published figures pixel for pixel.</p>" +
      ui.code(
        `pip install -e . -r resources/paper_requirements.txt jupyterlab
jupyter lab resources/lpdp_paper_experiments.ipynb`,
        { title: "shell" }
      ) +
      "<p>A test checks the notebook's layout and redraws the toy figures; the model searches run only in the notebook.</p>" +
      `<p class="source">Source: ${ui.file("resources/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "resources/lpdp_paper_experiments.ipynb", name: "Paper notebook", note: "Trains the models, explains them and saves every figure." },
            { file: "resources/paper_figures/", name: "Paper figures", note: "The published figures, the reference for the pixel test." },
            { file: "resources/paper_requirements.txt", name: "Pinned versions", note: "The exact package versions that reproduce the figures." },
            { file: "tests/integration/test_paper_notebook.py", name: "Notebook test", note: "Checks the layout and redraws the toy figures." },
            { file: "docs/paper.md", name: "User guide", note: "How to reproduce the paper, figure by figure." },
          ]),
      },
    ],
  });
})();
