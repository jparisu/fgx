"use strict";

/* Project: the files at the repository root, set up and conventions. */
(function () {
  const ui = FGX.ui;

  const group = (title, items) => `<h3>${title}</h3>` + ui.links(items);

  FGX.add({
    id: "project",
    title: "Project",
    kicker: "repository root",
    lead: "The files at the root of the repository: what fgx is and how to cite it, how to set it up, build and check it, and the rules for taking part.",
    mainTitle: "Root files",
    main:
      group("Read first", [
        { file: "README.md", name: "Read me", note: "What fgx does, how to install it and a first example; GitHub and PyPI show it." },
        { file: "CONTRIBUTING.md", name: "Contributing guide", note: "How to set up the project, run the checks and open a pull request." },
        { file: "CHANGELOG.md", name: "Changelog", note: "What changed in each version; every change adds an entry under “Unreleased”." },
        { file: "DATASETS.md", name: "Datasets", note: "Origin, citation, license and changes of every dataset fgx ships or loads." },
      ]) +
      group("Build and checks", [
        { file: "pyproject.toml", name: "Project settings", note: "Package metadata, dependencies and extras, the build, and the settings of ruff, mypy, pytest and coverage." },
        { file: "Makefile", name: "Makefile", note: "Every development command; <code>make help</code> lists them." },
        { file: ".pre-commit-config.yaml", name: "Pre-commit hooks", note: "File hygiene, ruff, mypy, codespell and a strict docs build; <code>make precommit</code> runs them, and so does CI." },
        { file: ".spelling/", name: "Spelling settings", note: "What codespell reads and skips, and the project's own words." },
        { file: ".python-version", name: "Python version", note: "The Python that pyenv and uv pick for the development environment." },
        { file: "mkdocs.yml", name: "Docs settings", note: "Navigation, theme and plugins of the user docs (see " + ui.slide("docs", "Documentation") + ")." },
        { file: ".readthedocs.yaml", name: "Read the Docs settings", note: "Builds the docs, and a preview of the site for each pull request." },
      ]) +
      group("Git", [
        { file: ".gitignore", name: "Ignored files", note: "Caches, build outputs, generated page data and local notes stay out of git." },
        { file: ".gitattributes", name: "Git attributes", note: "LF line endings, binary images, and <code>docs/</code> left out of GitHub's language stats." },
        { file: ".copier-answers.yml", name: "Template answers", note: "The answers given to the Copier template the project started from; <code>copier update</code> reads them." },
      ]) +
      group("License and community", [
        { file: "LICENSE", name: "License", note: "The MIT License of the code; the datasets keep their own licenses, listed in <code>DATASETS.md</code>." },
        { file: "CITATION.cff", name: "Citation", note: "How to cite fgx and its paper; GitHub shows it as “Cite this repository”." },
        { file: "CODE_OF_CONDUCT.md", name: "Code of conduct", note: "The Contributor Covenant 2.1, for everyone who takes part." },
        { file: "SECURITY.md", name: "Security policy", note: "The supported versions, and how to report a vulnerability privately." },
      ]),
  });

  FGX.add({
    id: "project/setup",
    title: "Set up and commands",
    kicker: "Makefile",
    lead: "How to get a working copy of fgx. One command creates the environment and installs every development tool; <code>make</code> then runs each check that CI runs.",
    main:
      ui.code(
        `git clone https://github.com/jparisu/fgx.git
cd fgx
make install          # creates .venv and installs fgx with every development extra
make test lint docs   # the usual checks`,
        { title: "shell" }
      ) +
      ui.table(
        ["Command", "What it does"],
        [
          ["<code>make test</code>", "the test suite; <code>TEST_ARGS=tests/fgx/coring</code> runs a part"],
          ["<code>make coverage</code>", "tests with coverage; fails under 85 %"],
          ["<code>make lint</code>", "ruff, format check, mypy (strict) and codespell"],
          ["<code>make format</code>", "apply ruff fixes and formatting"],
          ["<code>make precommit</code>", "every pre-commit hook, with the versions CI uses"],
          ["<code>make docs</code> · <code>make docs-check</code>", "build the user docs strictly · run every code example in them"],
          ["<code>make build</code>", "sdist and wheel into <code>dist/</code>"],
          ["<code>make experiments</code> · <code>make web-test</code>", "serve the web app with a fresh wheel · its unit tests (Node.js 22)"],
          ["<code>make devdocs</code> · <code>make diagrams</code>", "serve these pages · render their diagrams"],
          ["<code>make web</code>", "build and serve the whole site"],
        ]
      ),
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "CONTRIBUTING.md", name: "Contributing guide", note: "How to set up the project, run the checks and open a pull request." },
            { file: "Makefile", name: "Makefile", note: "Every development command; <code>make help</code> lists them." },
          ]),
      },
    ],
  });

  FGX.add({
    id: "project/conventions",
    title: "Code conventions",
    kicker: "src/ · tests/",
    lead: "The rules every file of fgx follows: names, file layout, types, docstrings and randomness. They make the code read the same everywhere, and the tools check most of them.",
    main:
      "<ul>" +
      "<li><b>Packages are gerunds</b>: <code>mathing</code>, <code>explaining</code>, <code>visualizing</code>.</li>" +
      "<li><b>One class per file</b>, named like the class: <code>Grid.py</code> holds <code>Grid</code>. Helpers of a package go in <code>_shared.py</code>; modules of functions use <code>snake_case</code>.</li>" +
      "<li><b>Names</b>: <code>snake_case</code> functions; <code>_protected</code>, <code>__private</code>.</li>" +
      "<li><b>Types everywhere</b>: <code>mypy --strict</code> passes.</li>" +
      "<li><b>Google docstrings</b> on every public name; code that implements an equation of the paper cites it (“paper Eq. (7)”). These pages read them.</li>" +
      "<li><b>Small functions</b>: McCabe complexity at most 10.</li>" +
      "<li><b>Reproducible randomness</b>: never <code>numpy.random</code> or <code>random</code>; take <code>rng: RandomGenerator | int | None</code> and resolve it with " +
      ui.slide("src/mathing/randoming/default_random", "<code>resolve_rng</code>") + ".</li>" +
      "<li><b>Tests</b>: the rules are on the " + ui.slide("tests", "Tests") + " page.</li>" +
      "</ul>",
  });
})();
