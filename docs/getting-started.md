# Getting Started

```python
import fgx

print(fgx.__version__)
```


```bash
fgx --version
```

## Locality Primitives

The `fgx.mathing.localiting` package provides a small locality interface and
two concrete implementations for quick experiments:

```python
import numpy as np

from fgx.mathing.localiting import DeltaLocality, UniformLocality

point1 = np.array([0.0, 0.0])
point2 = np.array([0.1, 0.1])

uniform = UniformLocality(0.5)
delta = DeltaLocality(0.2)

assert uniform(point1, point2) == 0.5
assert delta(point1, point2) == 1.0
```
