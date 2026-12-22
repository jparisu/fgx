"""One colour for both backends: from a name, a code or a palette, and back."""

from fgx.visualizing.coloring import Color

teal = Color.from_name("teal")
print(teal.to_hex(), teal.to_rgba())
print(Color.from_hex("#1f62b0").to_rgb(), Color.from_rgb((31, 98, 176)).to_hex())
print([Color.from_palette("viridis", k, amount=3).to_hex() for k in range(3)])
