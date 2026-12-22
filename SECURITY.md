# Security policy

## Supported versions

Only the latest release of `fgx` receives fixes.

| Version | Supported |
|---------|-----------|
| 1.x     | yes       |
| < 1.0   | no        |

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately, either with
[GitHub private vulnerability reporting](https://github.com/jparisu/fgx/security/advisories/new)
or by email to `javier.paris.u@gmail.com`.

Include what you found, how to reproduce it, and the affected version.
You should get an answer within two weeks.

## Scope

`fgx` runs models and reads data that you provide.
Loading an untrusted model (for example a pickle file) can run arbitrary code;
that risk belongs to the model format, not to `fgx`.
The web app runs fully in your browser: uploaded files never leave your machine.
