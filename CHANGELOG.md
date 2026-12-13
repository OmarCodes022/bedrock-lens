# Changelog

All notable changes to this project are documented here.

## [0.3.0] - 2026-12-13

### Fixed
- Embedding models (Titan Text Embeddings V2 and G1, Titan Multimodal) now get a price instead of N/A, and embedding calls are logged by `--setup` (#25).
- Prices no longer come from batch inference rates for models listed with both on-demand and batch prices.
- `--setup` no longer overwrites an existing logging configuration: S3 delivery, video and image logging and other settings are kept.
- `--setup` repairs logging that looks enabled but delivers nothing because its IAM role was deleted.
- Retention from `--setup --retention` is applied to the log group actually in use, not always the default one.
- Missing, expired or rejected credentials, SSO problems and network errors print one clear line instead of a traceback.
- `--since 0m` and huge values such as `--since 99999d` are rejected with a clear message instead of crashing.
- `--today` and `--yesterday` use your local timezone, matching the date in the table title.
- Pricing API calls now use the `--profile` you pass.
- Live mode keeps memory flat in long sessions and asks for the price of models first seen during the session when you exit.
- A missing log group is reported instead of showing an empty table.

### Added
- `--log-group` (and `BEDROCK_LENS_LOG_GROUP`). Without it, the log group is detected from your Bedrock logging configuration.
- `--version` / `-V`.
- `--yes` / `-y` for a non-interactive `--setup`; setup now lists its changes and asks first.
- Health check: an empty result explains why (logging off, deleted role, text or embedding delivery off).
- The IAM role created by `--setup` can only be assumed by Bedrock on behalf of your own account. Its permissions are granted through one inline policy per log group (`BedrockLensLogs-...`), so setup never edits other policies on the role.
- Test suite, CI on Python 3.10 to 3.14, and automated PyPI releases.

### Changed
- Python 3.10 or newer is now required. Python 3.9 reached end of life in October 2025 and is no longer available on GitHub's CI runners.

## [0.2.3]

Last release before the changelog was started.
