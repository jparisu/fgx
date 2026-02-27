# Utilizing: Decorators

## `fgx.utilizing.decorating.keyword_only.keyword_only`

- Arguments: method callable
- Returns: wrapped method callable
- Behavior: enforces keyword-only arguments after `self` and exposes keyword-only signature.

::: fgx.utilizing.decorating.keyword_only.keyword_only

## `fgx.utilizing.decorating.cache.cache_method`

- Arguments: method callable
- Returns: wrapped callable with `cache_clear(instance)` helper
- Behavior: per-instance memoization; supports hashable and non-hashable arguments.

::: fgx.utilizing.decorating.cache.cache_method
