# Security Policy

## Supported versions

Only the latest release on PyPI is supported with security fixes.

## Reporting a vulnerability

Please report vulnerabilities privately via [GitHub Security Advisories](https://github.com/NineNatthanarong/NRAG/security/advisories/new) — do not open a public issue. You should receive a response within a few days.

## Scope notes

- NRAG does no I/O: no network, no files, no subprocesses. It reads a string and returns a string.
- The most likely class of bug is slow input: a message that makes a rule's regular expression take far longer than usual (ReDoS). `tests/test_perf.py` guards the known cases; reports of new ones are very welcome.
