"""The description of a grid of panels: rows, columns, what is shared and the row heights."""

from fgx.visualizing.composing import GridShape

shape = GridShape(rows=2, cols=3, distribution_row=True, shared_y=True)
print(shape.total_rows())  # the distribution row counts
print(shape.resolved_row_heights())  # and it is shorter
