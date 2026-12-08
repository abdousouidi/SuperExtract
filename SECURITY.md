# Security Policy

## Reporting a Vulnerability

If you discover a security issue in SuperExtract (such as malformed PDF stream handling, path traversal in batch extraction, or server endpoint vulnerabilities), please email **Mohamed Abdou Souidi** at `mohamedabdou.souidi@univ-saida.dz` with a minimal reproduction case rather than opening a public issue before a fix is available.

## Operational Isolation Guidance

- **Process-Isolated Vector Capture:** SuperExtract isolates dense PDF vector capture in a dedicated child subprocess with OS-level memory watchdogs (`320 MiB` child / `384 MiB` parent bounds).
- **Linux `fork()` vs. `spawn`:** On Linux, `ru_maxrss` is monotonically inherited across `fork()`. Long-lived server callers should invoke SuperExtract via fresh subprocesses or `multiprocessing.get_context("spawn")` workers.
- **Untrusted PDFs:** When processing untrusted PDFs at scale, run inside a container with explicit cgroup v2 memory limits (see `Dockerfile` and `requirements-linux-lock.txt`).
