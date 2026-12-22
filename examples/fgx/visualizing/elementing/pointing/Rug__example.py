"""One tick per sample along a baseline: where the data is."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.paneling import MatplotlibPanel
from fgx.visualizing.elementing.pointing import Rug

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
panel.draw(Rug(RandomGenerator(0).normal(0.0, 1.0, 80)))
panel.save("rug.png")
