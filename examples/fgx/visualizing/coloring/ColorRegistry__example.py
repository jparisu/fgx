"""Colour names of your own: registered once, known everywhere a colour is named."""

from fgx.visualizing.coloring import Color, ColorRegistry

ColorRegistry().register("cunef-blue", (0.12, 0.38, 0.69, 1.0))
print(Color.from_name("cunef-blue").to_hex())
print("cunef-blue" in ColorRegistry())
