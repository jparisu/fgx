"use strict";

/* Tests: tests/. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "tests",
    title: "Tests",
    kicker: "tests/",
    lead: "The automated tests of fgx. They check that the code works, what it returns and how it fails, so a change that breaks behaviour is caught before it is merged; they never pin the code as it is today.",
    main:
      ui.table(
        ["Folder", "What it holds"],
        [
          ["<code>tests/fgx/</code>", "unit tests; the tree mirrors <code>src/fgx/</code>"],
          ["<code>tests/integration/</code>", "tests that join several modules, one file per feature"],
          ["<code>tests/manual/</code>", "notebooks a person runs and looks at: figures no assertion can judge"],
          ["<code>tests/smoke/</code>", "a script that imports the installed wheel from outside the checkout; CI runs it after the build"],
          ["<code>tests/*.py</code>", "every module imports, the lazy top-level names resolve, and the version is valid"],
        ]
      ) +
      "<p>Each public method gets happy paths, an edge case and an error case. Assert on behaviour; " +
      "a test that pins today's constants or layout fails on every intended change and proves nothing.</p>" +
      "<p><code>tests/conftest.py</code> puts <code>src</code> first on the import path and re-seeds the default random generator before each test, so every test is reproducible on its own.</p>" +
      ui.code(
        `make test                            # the whole suite
make test TEST_ARGS=tests/fgx/coring  # one part
make coverage                        # with coverage; fails under 85 %`,
        { title: "shell" }
      ) +
      `<p class="source">Source: ${ui.file("tests/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "tests/conftest.py", name: "Shared fixtures", note: "The import path and the seed every test starts from." },
            { file: "tests/smoke/installed_package.py", name: "Smoke test", note: "Checks an installed wheel; run it outside the checkout." },
            { file: "pyproject.toml", name: "Test settings", note: "The pytest options and the 85 % coverage threshold." },
          ]),
      },
    ],
  });
})();
