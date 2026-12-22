"""Colour names of your own: registered once, known everywhere a colour is named."""

from fgx.visualizing.coloring import Color, ColorRegistry

ColorRegistry().register("test-blue", (0.12, 0.38, 0.69, 1.0))
print(Color.from_name("test-blue").to_hex())
print("test-blue" in ColorRegistry())
