"use strict";

/* Hand-written content of the classes of fgx.mathing.dataholding (merged into their generated pages).
   Their examples and figures come from examples/fgx/mathing/dataholding/. */
(function () {
  FGX.page("src/mathing/dataholding/Grid", {
    lead: "The coordinates of a product grid: an ordered set of named one-dimensional axes, whose points are every combination of their values. It describes where something is evaluated without storing each point; fgx uses one axis per studied feature plus a <code>\"dataset_index\"</code> axis for the rows of the data.",
    main:
      '<p>The points of a grid are every combination of its axis values. In fgx the grid has one axis per studied feature, ' +
      'plus a last axis <code>"dataset_index"</code>: the rows of the dataset.</p>',
    sections: [
      {
        title: "Errors",
        html:
          "<ul><li>Empty <code>axes</code>, or an axis that is not 1-D → <code>ValueError</code>.</li>" +
          "<li><code>axes</code> neither a list nor a dict → <code>TypeError</code>.</li>" +
          "<li>Unknown key → <code>KeyError</code>.</li>" +
          "<li><code>point()</code> with the wrong number of indices → <code>ValueError</code>; an index out of range → <code>IndexError</code>.</li></ul>",
      },
    ],
  });

  FGX.page("src/mathing/dataholding/HyperPlane", {
    lead: "A value at every point of a <code>Grid</code>, such as the model's predictions or the locality weights. Keeping values and grid together lets the code read them, and reduce an axis with a statistic, by axis name rather than by array position.",
    main:
      "<p>Model predictions and locality weights are HyperPlanes over the grid. " +
      '<code>reduce</code> collapses one axis: the mean of the predictions over <code>"dataset_index"</code> is a PDP.</p>',
  });
})();
