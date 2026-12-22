"use strict";

/* Automation: .github/, the workflows and the GitHub templates. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "github",
    title: "Automation",
    kicker: ".github/",
    lead: "The GitHub setup that checks and ships fgx: workflows that test every pull request, publish the site and release each tagged version, and the templates for issues and pull requests.",
    main:
      ui.table(
        ["Workflow", "When", "What it does"],
        [
          ["<code>ci.yml</code>", "push to main, pull request", "pre-commit hooks; tests with Python 3.12 and 3.14 on Linux, and 3.14 on macOS and Windows; coverage; docs; web app tests; wheel build and smoke test"],
          ["<code>pages.yml</code>", "push to main, pull request", "builds the " + ui.slide("web", "site") + " with a fresh wheel, the page data and the diagrams; deploys it to GitHub Pages from main, and a preview of each pull request at <code>/pr-preview/pr-&lt;number&gt;/</code>"],
          ["<code>release.yml</code>", "tag <code>v*</code>", "checks the tag matches every version string, builds, and creates the GitHub release"],
        ]
      ) +
      "<p>Read the Docs builds a preview of the docs for every pull request. " +
      "Each month, Dependabot opens one pull request with the new versions of the GitHub actions and one with those of the Python dependencies.</p>" +
      `<p class="source">Source: ${ui.file(".github/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: ".github/workflows/ci.yml", name: "CI workflow", note: "Runs the checks, tests, docs and build on every pull request and push to main." },
            { file: ".github/workflows/pages.yml", name: "Pages workflow", note: "Builds the site, deploys it to GitHub Pages from main and publishes a preview of each pull request." },
            { file: ".github/workflows/release.yml", name: "Release workflow", note: "Checks the version strings and publishes a GitHub release for each <code>v*</code> tag." },
            { file: ".github/dependabot.yml", name: "Dependabot settings", note: "Monthly updates of the GitHub actions and the Python dependencies, one grouped pull request each." },
            { file: ".github/ISSUE_TEMPLATE/", name: "Issue templates", note: "Bug report and feature request forms, with links to the docs and to private security reports." },
            { file: ".github/PULL_REQUEST_TEMPLATE.md", name: "Pull request template", note: "What changed, how it was tested, and the checklist before review." },
            { file: "CHANGELOG.md", name: "Changelog", note: "What changed in each version." },
          ]),
      },
    ],
  });
})();
