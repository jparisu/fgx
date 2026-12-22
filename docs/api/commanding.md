# fgx._commanding

!!! warning "Work in progress"
    This package is private and a work in progress: its name starts with `_`,
    and its API may change or go away without notice.

The `fgx` command line; [Command line](../cli.md) describes its use.
Each command is also a function, handy in tests or scripts:

```python
from fgx._commanding import main

exit_code = main(["datasets"])
print(exit_code)
```

## Entry points

::: fgx._commanding.command_line.main

::: fgx._commanding.command_line.trim_borders_main

::: fgx._commanding.command_line.build_parser

## Commands

::: fgx._commanding.plot_command.configuration_from_arguments

::: fgx._commanding.plot_command.run_plot

::: fgx._commanding.datasets_command.run_datasets

::: fgx._commanding.datasets_command.datasets_table

::: fgx._commanding.trim_borders_command.run_trim_borders
