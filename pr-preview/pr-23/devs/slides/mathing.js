"use strict";

/* Hand-written content of fgx.mathing (merged into its generated page). */
FGX.page("src/mathing", {
  lead: "The mathematical methods, classes and functions that the explanations of fgx are built on. Keeping the maths in one place, with one meaning for each operation, makes it simple to review and to check for correctness; the other modules use it instead of writing their own.",
});

FGX.page("src/mathing/dataholding", {
  lead: "Data structures for values laid out on a grid of named axes. An explanation evaluates the model on such a grid, so these structures keep each value next to the coordinates it belongs to and let the rest of fgx address them by axis name.",
});

FGX.page("src/mathing/localiting", {
  lead: "Localities: ways to say how close two points are, as a weight where larger means closer. They are what makes an explanation local: PDP, m-PDP and l-PDP differ in the locality that weighs each point of the grid against the real data.",
});

FGX.page("src/mathing/distributing", {
  lead: "Probability distributions behind one interface: density, cumulative probability, mean, variance and sampling. fgx uses them to describe how a feature is distributed in the data; distributions with parameters and distributions fitted to data are interchangeable.",
});

FGX.page("src/mathing/randoming", {
  lead: "Seeded random numbers for the whole library. Every random step of fgx takes an <code>rng</code> argument that is resolved here, so any result can be reproduced from one seed.",
});
