"""A typed registry: names and aliases point to objects of one type, with an optional fallback."""

from fgx.utilizing.structuring import GenericRegistry

kernels = GenericRegistry(float)  # every entry must be a float
kernels.register("gaussian", 1.06, aliases=["normal", "rbf"])
kernels.register("epanechnikov", 2.34)
kernels.set_default("uniform", 1.0)

print(kernels.get("rbf"), kernels["epanechnikov"])  # an alias, a canonical name
print(kernels.keys(), kernels.aliases("gaussian"))
print(kernels.get("triangular"))  # a miss returns the fallback
print("rbf" in kernels, len(kernels))
try:
    kernels.register("cosine", "not a float")  # type: ignore[arg-type]
except TypeError as error:
    print("TypeError:", error)
