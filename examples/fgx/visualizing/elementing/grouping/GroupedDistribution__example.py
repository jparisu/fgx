"""Violins or boxes side by side: a class view for each category."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.grouping import GroupedDistribution
from fgx.visualizing.elementing.paneling import MatplotlibPanel

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
rng = RandomGenerator(0)
means = [0.0, 0.5, 2.0]  # one per season
data = [[rng.normal(mean + shift, 0.5, 80) for shift in (0.0, 1.0)] for mean in means]
panel.draw(GroupedDistribution(["winter", "spring", "summer"], ["no", "yes"], data))
panel.save("grouped_distribution.png")
