"""One line in separate pieces with one style: the bins of an m-PDP."""

import matplotlib.pyplot as plt

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.lining import LineParameter, SegmentedLine

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
segments = [([0.0, 1.0], [1.0, 1.2]), ([1.0, 2.0], [1.9, 2.0]), ([2.0, 3.0], [1.4, 1.3])]
SegmentedLine(
    segments, LineParameter(color=Color.from_name("saddlebrown"), linewidth=3)
).render_matplotlib(canvas)
canvas.save("segmented_line.png")
