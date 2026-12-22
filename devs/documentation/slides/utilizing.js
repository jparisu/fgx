"use strict";

/* Hand-written content of fgx.utilizing (merged into its generated pages). */
FGX.page("src/utilizing", {
  lead: "General tools that the rest of fgx builds on and that know nothing about explanations. Keeping them apart keeps the explanation code about explanations, and lets each tool be tested on its own.",
});

FGX.page("src/utilizing/structuring", {
  lead: "Containers that organise named objects. fgx looks up its techniques, localities and colours by name, with aliases and a fallback, through these registries.",
});

FGX.page("src/utilizing/imaging", {
  lead: "Image post-processing for the figures fgx saves. Pillow, which it needs, is optional: it is loaded only when a helper runs, so fgx imports without it.",
});
