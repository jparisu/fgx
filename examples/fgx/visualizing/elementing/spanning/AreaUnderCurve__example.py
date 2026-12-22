"""The region from a baseline up to a curve."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.paneling import MatplotlibPanel
from fgx.visualizing.elementing.spanning import AreaParameter, AreaUnderCurve

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
x = np.linspace(0.0, 6.0, 60)
AreaUnderCurve(x, 1.0 + np.sin(x), params=AreaParameter(alpha=0.4)).render_matplotlib(panel)
panel.save("area_under_curve.png")
