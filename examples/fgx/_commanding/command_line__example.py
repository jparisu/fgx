"""The fgx command, called from Python: the same arguments, and the exit code back."""

import contextlib
import sys

from fgx._commanding import main

with contextlib.redirect_stderr(sys.stdout):  # show the messages with the output
    print("exit code", main(["trim-borders", "missing.png"]))  # reported, not raised
    print("exit code", main(["plot", "--dataset", "penguins", "--dpi", "5000"]))
