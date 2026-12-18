# fgx.commanding

The `fgx` command line; [Command line](../cli.md) describes its use.
Each command is also a function, handy in tests or scripts:

```python
from fgx.commanding import main

exit_code = main(["datasets"])
print(exit_code)
```

## Entry points

::: fgx.commanding.command_line.main

::: fgx.commanding.command_line.trim_borders_main

::: fgx.commanding.command_line.build_parser

## Commands

::: fgx.commanding.plot_command.configuration_from_arguments

::: fgx.commanding.plot_command.run_plot

::: fgx.commanding.datasets_command.run_datasets

::: fgx.commanding.datasets_command.datasets_table

::: fgx.commanding.trim_borders_command.run_trim_borders
