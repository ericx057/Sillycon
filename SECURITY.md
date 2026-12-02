# Security Policy

## Supported Versions

| Sillycon | Supported |
|---|---|
| 0.1.x | Yes |

| Platform | Minimum |
|---|---|
| Hardware | Apple Silicon (M1 or later) |
| macOS | 15 |
| Xcode | 16 |
| CMake | 3.22 |
| C++ | C++20 |

## Reporting a Vulnerability

Report vulnerabilities privately through GitHub Security Advisories on this repository ("Report a vulnerability"). Do not open public issues for security problems.

The HTTP server binds to `127.0.0.1` by default and is intended for local use only. Model files are untrusted input; GGUF parsing validates offsets and sizes before mapping tensors.
