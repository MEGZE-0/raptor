# Security Policy

## Reporting a Vulnerability

If you discover a security issue in RAPTOR (such as command injection, unintended network exposure, or unsafe file handling in the local dashboard or downloader), please report it responsibly:

- Open a private security advisory on GitHub at **https://github.com/MEGZE-0/raptor/security/advisories/new**, or
- Open an issue without posting exploit payloads or sensitive tokens.

## Security Design Notes

- `raptor dashboard` binds to `127.0.0.1` by default and rejects cross-origin `POST` requests.
- `raptor serve --auth` generates local API keys (`raptor-...`) stored in `~/.raptor/serve.key` and never exposes them in `status()` or `/api/server`.
- `raptor pull` verifies SHA-256 checksums against Hugging Face LFS metadata when provided.
