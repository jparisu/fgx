"use strict";

/* Website: web/, the landing page of the site. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "web",
    title: "Website",
    kicker: "web/",
    lead: "The front of the fgx site on GitHub Pages: the landing page that links the web app and these pages, and the script that assembles the three into one site.",
    main:
      ui.table(
        ["Path in the site", "Source", "Content"],
        [
          ["<code>/</code>", "<code>web/index.html</code>", "the landing page: it links the two parts"],
          ["<code>/experiments/</code>", "<code>apps/experiments/</code>", "the " + ui.slide("apps/experiments", "web app")],
          ["<code>/devs/</code>", "<code>devs/documentation/</code>", "these " + ui.slide("devs", "developer pages")],
        ]
      ) +
      "<p>Each part also works alone. <code>web/build_site.py</code> copies the three into one folder; " +
      "the Pages workflow builds them and deploys the result from main.</p>" +
      ui.code(`make web   # builds the whole site into build/site and serves it`, { title: "shell" }) +
      `<p class="source">Source: ${ui.file("web/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "web/README.md", name: "Site guide", note: "Which folder each part of the site comes from." },
            { file: "web/build_site.py", name: "Site builder", note: "Copies the landing page and the two parts into one folder." },
            { file: ".github/workflows/pages.yml", name: "Pages workflow", note: "Builds the site, deploys it to GitHub Pages from main and publishes a preview of each pull request." },
          ]),
      },
    ],
  });
})();
