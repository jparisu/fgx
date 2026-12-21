"""An element that draws nothing: a placeholder where a plot is optional."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.grouping import Empty

_, ax = plt.subplots()
Empty().render_matplotlib(MatplotlibCanvas(ax))
print(len(ax.lines), len(ax.patches), len(ax.collections))
