"""Crop the blank margin around a figure; a tolerance also trims near-white noise."""

import numpy as np
from PIL import Image

from fgx.utilizing.imaging import trim_white_borders

# A 160 x 110 white image with content in the middle and a faint near-white halo.
pixels = np.full((110, 160, 3), 255, np.uint8)
pixels[15:95, 20:140] = 250  # near-white halo, as anti-aliasing leaves
pixels[30:80, 40:120] = (31, 98, 176)  # the content
image = Image.fromarray(pixels)
image.save("before.png")

exact = trim_white_borders(image)  # tolerance 0: the halo is content
loose = trim_white_borders(image, tolerance=10)  # the halo is background
print(image.size, exact.size, loose.size)
loose.save("after.png")
