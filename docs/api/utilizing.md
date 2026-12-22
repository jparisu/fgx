# fgx.utilizing

General helpers: typed registries, a singleton base class and an image trimming function.

```python
from fgx.utilizing import GenericRegistry, GenericSingleton, trim_white_borders
```

`trim_white_borders` needs Pillow, which comes with the `image` extra
(`pip install "fgx[image] @ git+https://github.com/jparisu/fgx.git"`).

## Registries and singletons

::: fgx.utilizing.structuring.GenericRegistry.GenericRegistry

::: fgx.utilizing.structuring.GenericSingleton.GenericSingleton

## Images

::: fgx.utilizing.imaging.trim_white_borders.trim_white_borders
