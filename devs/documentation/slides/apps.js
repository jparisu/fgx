"use strict";

/* Applications: apps/. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "apps",
    title: "Applications",
    kicker: "apps/",
    lead: "Programs that use fgx to do a complete job, for users or for maintainers. They live in the repository and are not installed with the package.",
    main: `<p class="source">Source: ${ui.file("apps/")}</p>`,
  });

  FGX.add({
    id: "apps/experiments",
    title: "Experiments",
    kicker: "apps/experiments/",
    lead: "The fgx web app. It runs the real library in the browser, so anyone can explain a model on a bundled dataset or their own CSV with nothing to install, and get the figure, the model score and the equivalent Python script.",
    main:
      "<p>A static page. Pyodide (Python in the browser) loads the real fgx wheel and calls " +
      ui.slide("src/_applying/json_api", "<code>_applying.json_api</code>") +
      ". It shows the figure, the model score and the equivalent Python script. GitHub Pages publishes it at <code>/experiments/</code>.</p>" +
      ui.code(
        `make experiments   # builds a fresh wheel and serves the app alone
make web-test      # its JavaScript tests (Node.js 22)`,
        { title: "shell" }
      ) +
      `<p class="source">Source: ${ui.file("apps/experiments/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "apps/experiments/README.md", name: "Web app guide", note: "What the app does and how to run and test it." },
            { file: "apps/experiments/js/", name: "Web app code", note: "The page, its state and the worker that runs fgx with Pyodide." },
            { file: "apps/experiments/tests/", name: "Web app tests", note: "Node tests of the page, the state, the client and the worker." },
            { file: "docs/web-app.md", name: "User guide", note: "How to use the app." },
          ]),
      },
    ],
  });

  FGX.add({
    id: "apps/rebuild_bike_sharing",
    title: "Bike-sharing rebuild",
    kicker: "apps/rebuild_bike_sharing.py",
    lead: "A script that rebuilds the bundled bike-sharing file from the UCI original. It records every change made to the public data, so anyone can check where the bundled file comes from and reproduce it byte for byte.",
    main:
      "<p>It applies to the UCI <code>day.csv</code> file the changes of C. Molnar's <i>Interpretable Machine Learning</i>: " +
      "real units, labels for the codes, two added columns and three dropped days. The result matches the bundled file byte for byte.</p>" +
      ui.code(
        `python apps/rebuild_bike_sharing.py day.csv --output bike_sharing.csv
cmp bike_sharing.csv src/fgx/datasetting/data/bike_sharing_molnar_dataset.csv`,
        { title: "shell" }
      ) +
      `<p class="source">Source: ${ui.file("apps/rebuild_bike_sharing.py")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "DATASETS.md", name: "Datasets", note: "Origin, license and changes of every dataset fgx ships." },
            { file: "tests/integration/test_bike_sharing_rebuild.py", name: "Rebuild test", note: "Rebuilds the bundled file from a UCI-style copy." },
            { slide: "src/datasetting", name: "datasetting", note: "The module that loads the bundled datasets." },
          ]),
      },
    ],
  });
})();
