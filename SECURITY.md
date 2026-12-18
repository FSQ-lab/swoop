# Security Policy

Swoop controls a real desktop session (mouse, keyboard, window focus, and accessibility trees). Security and user control are first-class design constraints.

## Built-in Safety Guardrails

### High-Risk Action Confirmation
Before executing potentially destructive or irreversible actions, Swoop pauses and prompts the user for explicit confirmation (unless `--auto-confirm` or `/auto on` is explicitly enabled):
- Destructive shell commands (e.g., `rm -rf`, `sudo`, `mkfs`, `dd`, `chmod 777`, `curl | sh`)
- Destructive UI targets (buttons or elements matching keywords such as delete, remove, erase, format, purchase, pay, transfer, send, submit)
- Window-closing and form-submission hotkeys (e.g., `cmd+q`, `alt+f4`, `cmd+enter`, `ctrl+enter`)

### Instant Human-First Interrupt
- Press `Esc` twice (`Esc × 2`) or `Ctrl+C` in the TUI at any time to abort an in-flight burst or running task immediately.

### Local Credential Storage (`0600`)
- Provider tokens and API keys configured via `/login` are stored locally in `~/.config/swoop/auth.json` (or `$SWOOP_CONFIG_DIR/auth.json`).
- On POSIX systems, `auth.json` is written atomically with `0600` permissions (owner read/write only).
- Credentials can be removed at any time with `/logout [provider]`.
- OAuth error responses are sanitized locally so raw upstream payloads are not leaked to logs or UI output.

### Zero Telemetry
- Swoop collects **no** analytics, usage telemetry, or crash reports.
- Screenshots and accessibility snapshots are sent **only** to the model provider you explicitly configure.

## Reporting a Vulnerability

If you discover a security vulnerability in Swoop (such as a guardrail bypass, credential leak, or command injection):

1. **Do not** open a public GitHub issue with exploit details.
2. Report it privately via [GitHub Security Advisories](https://github.com/houlianpi/swoop/security/advisories/new).
3. Include a clear description of the issue, reproduction steps, affected platform/version, and potential impact.

We will acknowledge reports promptly and coordinate a fix before public disclosure.
