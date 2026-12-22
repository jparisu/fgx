"""The checked settings of a run: readable from JSON, and strict about its values."""

from fgx._applying import ApplicationConfiguration

configuration = ApplicationConfiguration.from_mapping(
    {"dataset": "bike_sharing", "features": ["temp"], "techniques": ["PDP", "lpdp"], "seed": 7}
)
print(configuration.techniques, configuration.model, configuration.seed)  # aliases are resolved
print(ApplicationConfiguration.from_mapping(configuration.to_mapping()) == configuration)
try:
    ApplicationConfiguration(dataset="bike_sharing", dpi=5000)
except ValueError as error:
    print("ValueError:", error)
