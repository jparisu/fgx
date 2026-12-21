"""The row under the curves: where the data of a feature is, as bars, ticks and a density."""

import matplotlib.pyplot as plt

from fgx.explaining import FeatureDistributionBox
from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas

_, ax = plt.subplots(figsize=(4.8, 1.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
values = RandomGenerator(0).normal(20.0, 5.0, 200)
FeatureDistributionBox().render(values, canvas, "matplotlib", params={"pdf": True})
canvas.save("distribution.png")
