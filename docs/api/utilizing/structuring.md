# Utilizing: Structuring

## `fgx.utilizing.structuring.GenericSingleton`

- Arguments: target class type
- Returns: singleton wrapper
- Behavior: creates one instance per process with thread-safe lazy initialization.

::: fgx.utilizing.structuring.GenericSingleton.GenericSingleton

## `fgx.utilizing.structuring.GenericRegistry`

- Arguments: optional `name_convention` callable
- Returns: registry instance
- Behavior: registers values by name/aliases, supports overwrite, alias management, and lookup.

::: fgx.utilizing.structuring.GenericRegistry.GenericRegistry

## `fgx.utilizing.structuring.GenericEnumRegistry`

- Type: Enum base class
- Behavior: value retrieval, normalized matching (`find`), aliases, and default entry support.

::: fgx.utilizing.structuring.GenericEnumRegistry.GenericEnumRegistry

## `fgx.utilizing.structuring.GenericParameter`

- Type: dataclass-oriented base class
- Behavior: update/create from dict, alias remapping, enum conversion, and serialized output formats.

::: fgx.utilizing.structuring.GenericParameter.GenericParameter

## `fgx.utilizing.structuring.GenericFactory`

- Type: constructor registry
- Behavior: registers constructors and instantiates objects by registered key.

::: fgx.utilizing.structuring.GenericFactory.GenericFactory
