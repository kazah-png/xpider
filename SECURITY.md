# Security Policy

## Scope

Serio-X is a prerelease research runtime. It is not a sandbox and must not be
used to execute untrusted PE files. Explicitly registered Python callbacks are
trusted host code and are outside any guest-security boundary.

Potentially relevant reports include parser resource exhaustion, incorrect
guest-memory permissions, unintended host-data exposure, and failures of the
documented execution limits.

## Reporting a vulnerability

Do not publish exploit details, proprietary binaries, firmware, keys, or game
content in a public issue.

Use GitHub private vulnerability reporting for this repository when it is
available. If it is unavailable, first ask the repository owner for a private
reporting channel using only a high-level description.

A useful private report includes:

- affected commit or release;
- Python version and operating system;
- a minimal self-authored or synthetic reproduction;
- expected and actual behavior;
- impact and any practical mitigation.

There is no security-service-level agreement for this experimental project.
Please allow maintainers time to reproduce and prepare a fix before public
disclosure.
