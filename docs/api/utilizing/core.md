# Utilizing: Core Utilities

## `fgx.utilizing.types.is_hashable`

- Arguments: `obj: object`
- Returns: `bool`
- Behavior: checks whether the object is hashable, including recursive checks for tuple/frozenset contents.

::: fgx.utilizing.types.is_hashable

## `fgx.utilizing.names.naming_convention`

- Arguments: `name: str`
- Returns: `str`
- Behavior: lowercases text and removes punctuation and spaces.

::: fgx.utilizing.names.naming_convention

## `fgx.utilizing.names.Naming_convention`

- Arguments: `name: str`
- Returns: `str`
- Behavior: backward-compatible alias to `naming_convention`.

::: fgx.utilizing.names.Naming_convention

## `fgx.utilizing.exceptions.ThisShouldNotHappen`

- Type: custom exception
- Behavior: indicates impossible or invalid internal state.

::: fgx.utilizing.exceptions.ThisShouldNotHappen
