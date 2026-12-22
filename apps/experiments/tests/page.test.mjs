// Static checks of apps/experiments/index.html against apps/experiments/js/app.js; no browser needed.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
const app = readFileSync(new URL("../js/app.js", import.meta.url), "utf8");
const css = readFileSync(new URL("../css/style.css", import.meta.url), "utf8");

const ids = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]));

function controls() {
  return [...html.matchAll(/<(input|select|textarea)\b([^>]*)>/g)].map((match) => ({
    tag: match[1],
    attributes: match[2],
    id: /\sid="([^"]+)"/.exec(match[2])?.[1] ?? null,
  }));
}

describe("index.html", () => {
  it("has every element app.js looks up", () => {
    const wanted = [...app.matchAll(/byId\("([^"]+)"\)/g)].map((match) => match[1]);
    assert.ok(wanted.length > 50);
    assert.deepEqual(wanted.filter((id) => !ids.has(id)), []);
  });

  it("has every element named by a form field", () => {
    const block = /const FIELD_IDS = Object\.freeze\(\{([\s\S]*?)\}\);/.exec(app)[1];
    const wanted = [...block.matchAll(/:\s*"([^"]+)"/g)].map((match) => match[1]);
    assert.ok(wanted.length > 20);
    assert.deepEqual(wanted.filter((id) => !ids.has(id)), []);
  });

  it("labels every input and select", () => {
    const wrapped = new Set(
      [...html.matchAll(/<label\b[^>]*>([\s\S]*?)<\/label>/g)].flatMap((match) =>
        [...match[1].matchAll(/\sid="([^"]+)"/g)].map((inner) => inner[1]),
      ),
    );
    const labelled = new Set([...html.matchAll(/<label\b[^>]*\sfor="([^"]+)"/g)].map((match) => match[1]));
    const missing = controls().filter(
      (control) =>
        !control.attributes.includes("aria-label") && !labelled.has(control.id) && !wrapped.has(control.id),
    );
    assert.deepEqual(missing, []);
  });

  it("has unique ids, a language, the privacy note and the paper placeholder", () => {
    const all = [...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]);
    assert.equal(all.length, ids.size);
    assert.match(html, /<html lang="en">/);
    assert.match(html, /Your data never leaves your browser\./);
    assert.match(html, /PAPER LINK PLACEHOLDER/);
    assert.match(html, /<script type="module" src="js\/app\.js"><\/script>/);
  });
});

describe("style.css", () => {
  it("supports dark mode, visible focus and narrow screens", () => {
    assert.match(css, /@media \(prefers-color-scheme: dark\)/);
    assert.match(css, /:focus-visible\s*\{[^}]*outline:/);
    assert.match(css, /@media \(max-width: 900px\)/);
  });
});
