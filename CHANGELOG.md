# Changelog

All notable changes to this project are documented here.

## [1.1.0] - 2026-12-14

### Added
- Multi-region: `--region` can be repeated (or given a comma-separated list) to add up several regions in one run, read concurrently. `--all-regions` reads every region where Bedrock model invocation logging to CloudWatch is turned on; regions without it, or not enabled for the account, are skipped quietly. Rejected or missing credentials are reported as such, and a region that can't be checked (access denied, timeout) is reported and makes the run exit with 1. Each region is priced at its own rates. A Region column (and a `region` field in CSV and JSON) appears only when more than one region is read (#17).
- Multi-account: `--profile` can be repeated (or given a comma-separated list); each profile is read with its own session, and profiles combine with regions (every profile in every region). With several profiles, each profile's account is looked up once with `sts:GetCallerIdentity`; a profile whose account and region are already read through another profile is skipped with a note on stderr, so one account is never counted twice (events read twice are also dropped by account, region and event ID). An Account column (and an `account` field in CSV and JSON) shows the account ID, or the profile name when it can't be found, only when more than one profile is used (#21).
- With several regions or profiles, a region or account that fails (for example a missing log group, denied access or a timeout) is reported and the others are still shown; the run then exits with 1, even when a threshold is exceeded, because the data is incomplete. A threshold alert on partial data says so, on stderr and in `--notify` messages.
- `--by tag:KEY` breaks the usage down by the value of the `requestMetadata` key KEY, set per call with the Converse `requestMetadata` field or the `X-Amzn-Bedrock-Request-Metadata` header. Calls without it are grouped under `(untagged)` in the table, and have an empty `tag` (CSV) or `null` (JSON) in exports, so they never mix with a real tag value. In CSV and JSON the first column is then `tag` instead of `period` (#16).
- `--threshold-model MODEL=USD` (repeatable) sets a spend threshold for one model or family, added up across regions and accounts. MODEL matches (case-insensitive) a model ID with or without its provider (`claude-3-haiku-20240307-v1`) or a display name (`Claude 3 Haiku`); an ID prefix that ends at a version boundary (`claude-sonnet-4` matches Claude Sonnet 4 but not Claude Sonnet 4.5); or a glob with `*` on the ID or display name (`*haiku*`). Exceeding it, or `--threshold`, exits with 3 and prints the exceeded per-model thresholds, with the models they matched, on stderr. Live mode reports each threshold once, when first crossed (#18).
- `--notify URL` and `--notify sns:TOPIC_ARN` (repeatable) send an alert when `--threshold` or `--threshold-model` is exceeded: a JSON POST of `{text, total_usd, threshold, breaches, label}` to a webhook (Slack and similar show `text`), or an SNS publish with the same JSON (email and SMS subscribers get `text`) using the first profile. Sent once per run, or once per threshold in live mode. A failed notification is a warning on stderr and never stops the run. SNS needs `sns:Publish` (#19).
- `--all-regions` skips regions whose endpoint cannot be reached (regions not enabled for the account) quietly, instead of reporting them as errors.

## [1.0.0] - 2026-12-14

### Added
- `--by day|hour` breaks the usage table down per local day or hour, with a subtotal per period. Works with `--today`, `--yesterday`, `--week` and `--since` (#24). Hours are real (UTC) hours shown in local time: when clocks go back, the repeated hour is two rows, each labelled with its UTC offset (for example `2026-10-25 02:00 +02:00` and `2026-10-25 02:00 +01:00`). The live sparkline counts hours the same way.
- `--output table|csv|json` (`-o`) writes machine-readable usage to stdout; status lines, warnings and errors go to stderr. Columns, in order: `period` (only with `--by`), `model_id`, `model`, `calls`, `input_tokens`, `output_tokens`, `cache_write_tokens`, `cache_read_tokens`, `total_tokens` (sum of the four token columns), `cost_usd`, `cost_per_call_usd`, `price_known`. Costs are rounded to 8 decimal places and never written in scientific notation (CSV pads them, as in `0.00000350`; JSON writes plain numbers such as `0.0000035`). They are empty (CSV) or `null` (JSON) for models without a price. JSON is one object with `label`, `start`, `end`, `by`, `rows` and `total` (#20).
- Cost/Call column in the table, and `cost_per_call_usd` in exports (#22). In the export total it divides the priced cost by the calls to priced models only, and is `null` when no call is priced. `--threshold` also compares the cost of priced models only.
- `--today` shows the burn rate so far and a projection to the end of the day, on one line under the table (#15).
- Live mode shows an hourly spend sparkline (last 24 hours at most) under the table (#23).
- Exit codes: 0 on success, 1 on errors (missing log group, AWS errors), 3 when `--threshold` is exceeded, so it can gate CI jobs and cron scripts. In live mode the code is returned on exit. Invalid options exit with 2, as before, so the two never clash.

### Changed
- Ranges longer than one day (for example `--week` or `--since 30d`) are read with CloudWatch Logs Insights, which is much faster than scanning events. Ranges are split automatically when a query hits the 10,000 row limit. This needs `logs:StartQuery` and `logs:GetQueryResults`; without them, or if a query fails, bedrock-lens falls back to `logs:FilterLogEvents` as before. Logs Insights is billed per GB of logs scanned; a query interrupted with Ctrl+C or a failed poll is stopped so it does not keep scanning. Short ranges and live mode still use `FilterLogEvents` (#12).
- Warnings about the price overrides file are printed to stderr.
- With `--output csv|json`, a missing AWS profile or region is reported on stderr too, so stdout only ever carries data.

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
