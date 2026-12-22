"""Reads the tables people have: the delimiter is guessed and decimal commas are understood."""

from fgx._applying import read_table

english = read_table("price,city\n1.5,Madrid\n2.25,Paris\n")
spanish = read_table("precio;ciudad\n1,5;Madrid\n2,25;Paris\n")
print(english["price"].tolist(), spanish["precio"].tolist())
print(spanish.dtypes.astype(str).to_dict())
