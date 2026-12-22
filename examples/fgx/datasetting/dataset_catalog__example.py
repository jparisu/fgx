"""The bundled datasets by name: list them, read what they are, load one."""

from fgx.datasetting import dataset_metadata, dataset_names, load_dataset

for name in dataset_names():
    print(f"{name:25}", dataset_metadata(name).license)

penguins = load_dataset("penguins")
print(penguins.feature_dataframe().columns.tolist(), penguins.target_column())
