"""An element that draws nothing: a placeholder where a plot is optional."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.grouping import Empty
from fgx.visualizing.elementing.paneling import MatplotlibPanel

_, ax = plt.subplots()
Empty().render_matplotlib(MatplotlibPanel(ax))
print(len(ax.lines), len(ax.patches), len(ax.collections))
