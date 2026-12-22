"""fgx trim-borders: crop the blank margin of a saved figure."""

import matplotlib.pyplot as plt

from fgx._commanding import main

figure = plt.figure(figsize=(4.0, 3.0))
figure.add_axes((0.3, 0.3, 0.4, 0.4)).plot([0, 1, 2], [0, 1, 0.5])  # lots of blank margin
figure.savefig("before.png")
main(["trim-borders", "before.png", "--output", "after.png"])
