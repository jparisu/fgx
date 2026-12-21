"use strict";

/* Hand-written content of fgx.visualizing (merged into its generated pages). */
FGX.page("src/visualizing", {
  lead: "The drawing layer of fgx. Everything draws on a canvas that hides whether matplotlib or plotly is behind it, so an explanation is drawn once and comes out as a paper figure or as an interactive one.",
});

FGX.page("src/visualizing/coloring", {
  lead: "Colours that mean the same on both backends, made from a name, a code or a palette, and a registry for names of your own.",
});

FGX.page("src/visualizing/composing", {
  lead: "Lays out a figure of many panels: a description of the grid goes in, and a canvas for each cell comes out, with one export for the whole figure.",
});

FGX.page("src/visualizing/elementing", {
  lead: "The smallest things that can be drawn. Each element holds its data and its style, and knows how to draw itself on either backend, so bigger plots are only combinations of elements.",
});

FGX.page("src/visualizing/elementing/basing", {
  lead: "The contract every element follows: how it draws on each backend, and how a style is given, completed and checked.",
});

FGX.page("src/visualizing/elementing/boxing", {
  lead: "Summaries of one sample: its quartiles as a box, or its whole shape as a violin.",
});

FGX.page("src/visualizing/elementing/canvasing", {
  lead: "What an element draws on. A canvas wraps matplotlib axes or a plotly figure and saves, exports and shows either the same way.",
});

FGX.page("src/visualizing/elementing/grouping", {
  lead: "Elements that hold others, or nothing: draw several as one, or keep a place where a plot is optional.",
});

FGX.page("src/visualizing/elementing/histograming", {
  lead: "Samples counted in bins, for one group or several stacked. The bins are computed once, so both backends draw the same bars.",
});

FGX.page("src/visualizing/elementing/lining", {
  lead: "Lines in every form an explanation needs: plain, in pieces, in bundles of hundreds, or fading and thinning where there is little data.",
});

FGX.page("src/visualizing/elementing/pointing", {
  lead: "Markers: one point, a cloud with a size for each, or points with their error.",
});

FGX.page("src/visualizing/elementing/spanning", {
  lead: "Filled regions: under a curve, between two, or stacked so they add up.",
});

FGX.page("src/visualizing/plotting", {
  lead: "Ready-made plots built from the elements: the ones explanations use, such as a cloud of ICE curves, a curve with its band or a distribution.",
});

FGX.page("src/visualizing/surfacing", {
  lead: "Drawing in three dimensions, up to the ridgeline that shows how a whole distribution moves along a feature.",
});
