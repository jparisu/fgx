"""A cloud of curves that stays readable: the more curves, the more transparent."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.lining import LineCloud
from fgx.visualizing.elementing.paneling import MatplotlibPanel

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
x = np.linspace(0.0, 6.0, 60)
shifts = RandomGenerator(0).normal(0.0, 0.5, 150)
cloud = LineCloud([np.sin(x) + shift for shift in shifts], x=x, color=Color.from_name("steelblue"))
panel.draw(cloud)
print("opacity of each curve:", round(cloud.effective_alpha(), 3))
panel.save("line_cloud.png")
