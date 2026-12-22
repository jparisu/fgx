"""What a run returns: the figure, the score, the notes, and a script that repeats it."""

from fgx._applying import ApplicationConfiguration, run_application

configuration = ApplicationConfiguration(
    dataset="bike_sharing", features=["temp"], model="linear", max_rows=200, grid_size=30
)
result = run_application(configuration)
print(result.media_type, len(result.image) > 0, result.features)
for note in result.warnings:
    print("-", note)
code = result.python_code.split('"""')[2].strip()  # the script, after its docstring
print(code[: code.index("\n\n\n")] if "\n\n\n" in code else code[:900])
