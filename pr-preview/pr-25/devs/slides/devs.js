"use strict";

/* Developer information: devs/documentation/, these pages and the diagrams. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "devs",
    title: "Developer information",
    kicker: "devs/documentation/",
    lead: "These developer pages and the design diagrams of fgx, for the people who work on its code. The Library pages and the graphs are generated from the code, so they stay in step with it.",
    main:
      "<ul>" +
      "<li><b>Developer pages</b> (these): GitHub Pages publishes them at <code>/devs/</code>. " +
      "The Library pages and the graphs come from <code>data/imports.js</code>, generated from the code.</li>" +
      "<li><b>Diagrams</b>: PlantUML files in <code>diagrams/</code>, in folders that mirror <code>src/</code>; " +
      "each one shows on the page of its folder, rendered to SVG with Java and Graphviz.</li>" +
      "</ul>" +
      ui.code(
        `make devdocs-data   # regenerate data/imports.js after a code change
make diagrams       # render the diagrams (downloads PlantUML the first time)
make devdocs        # serve these pages alone`,
        { title: "shell" }
      ) +
      "<p>Hand-written content goes in <code>slides/*.js</code>. <code>FGX.page(\"src/…\", {lead, main, sections})</code> merges it into a generated Library page; " +
      "<code>FGX.add({id, title, lead, main, sections})</code> adds a page.</p>" +
      `<p class="source">Source: ${ui.file("devs/documentation/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "devs/documentation/README.md", name: "Developer pages guide", note: "How these pages are built, opened and extended." },
            { file: "devs/documentation/diagrams/", name: "Diagrams", note: "PlantUML class and sequence diagrams, in folders that mirror <code>src/</code>." },
            { file: "devs/documentation/tools/build_imports.py", name: "Data generator", note: "Reads the code and writes the graph, docstrings and API of every part." },
            { file: "devs/documentation/tools/render_diagrams.py", name: "Diagram renderer", note: "Renders every diagram to SVG with PlantUML." },
          ]),
      },
    ],
  });
})();
