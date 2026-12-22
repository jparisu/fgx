"""fgx plot: train, explain and save a figure in one command."""

from fgx._commanding import main

command = (
    "plot --dataset bike_sharing --features temp hum --techniques PDP l-PDP --output bikes.png"
)
print("$ fgx", command, "--output bikes.png")
main([*command.split(), "--output", "bikes.png"])
