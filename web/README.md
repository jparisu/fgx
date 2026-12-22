# fgx site

The landing page of the site published on GitHub Pages at <https://jparisu.github.io/fgx/>.
It links the two parts, which live in their own folders and also work alone:

| Path in the site | Source | Content |
|------|--------|---------|
| `/` | `web/index.html` | This landing page. |
| `/experiments/` | `apps/experiments/` | The web app: runs fgx in the browser with Pyodide. |
| `/devs/` | `devs/documentation/` | The developer pages: how fgx is built, with its graph and diagrams. |

`web/build_site.py` puts them together; `.github/workflows/pages.yml` builds the result and pushes it
to the `gh-pages` branch. Each pull request gets its own copy at `/pr-preview/pr-<number>/`
(see the Deploy section of `apps/experiments/README.md`).
Locally, `make web` builds the whole site into `build/site` and serves it at <http://127.0.0.1:8000>.
