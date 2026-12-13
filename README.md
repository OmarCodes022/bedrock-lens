# bedrock-lens

Real-time token usage and cost monitoring for AWS Bedrock, because Cost Explorer won't tell you until tomorrow.

![bedrock-lens screenshot](assets/screenshot.png)

## The problem

When running Bedrock agents, you're flying blind. AWS Cost Explorer has a 24–48 hour lag. CloudWatch has live data, but getting to it requires knowing the log group name, converting dates to epoch milliseconds, parsing deeply nested JSON, and doing the cost math yourself.

There's no `bedrock usage` command. This is that command.

## Install

```bash
pip install bedrock-lens
```

Or with uv:

```bash
uv tool install bedrock-lens
```

## Usage

```bash
bedrock-lens                        # today's usage (default)
bedrock-lens --yesterday
bedrock-lens --week
bedrock-lens --since 2h             # last 2 hours
bedrock-lens --since 30m            # last 30 minutes
bedrock-lens --since 1d             # last 1 day
bedrock-lens --live                 # tail mode, refreshes every 5s
bedrock-lens --since 1h --live      # live tail for the last hour
bedrock-lens --live --threshold 2   # alert when spend crosses $2
bedrock-lens --setup                # one-time setup wizard (also repairs broken logging)
bedrock-lens --version
```

```bash
# different profile / region / log group
bedrock-lens --profile my-profile --region us-west-2
bedrock-lens --log-group my/custom/group
```

`--today` and `--yesterday` follow your local timezone. The log group is detected from your Bedrock logging configuration, so you only need `--log-group` (or `BEDROCK_LENS_LOG_GROUP`) to read a different one.

## First-time setup

Bedrock doesn't log invocations by default. Run the setup wizard once per region:

```bash
bedrock-lens --setup
```

It shows what it will change and asks before doing anything (`--yes` skips the question). It creates the CloudWatch log group, an IAM role that only Bedrock acting for your account can assume, and turns on model invocation logging for text and embedding models. After that, every Bedrock call shows up within about a minute.

Setup is safe to run on an account that already has logging configured: it keeps your other settings (an S3 destination, image or video logging) and only changes what's missing. It also repairs logging that looks enabled but silently delivers nothing, for example when the IAM role in the configuration was deleted. When you get an empty table, `bedrock-lens` checks for these problems and tells you what's wrong.

By default, the log group is created with no retention policy (AWS keeps logs forever). Use `--retention` to control this:

```bash
bedrock-lens --setup --retention 90   # expire logs after 90 days
bedrock-lens --setup --retention 0    # remove any existing retention policy
```

Omitting `--retention` leaves any existing policy untouched.

If you don't have IAM permissions to create roles, the wizard prints the exact policies and CLI command to hand off to your admin.

## How it works

Bedrock writes a JSON record to CloudWatch (by default `/aws/bedrock/model-invocations`) for every model call. Each record contains the model ID, input token counts, and output token count. `bedrock-lens` reads those records, applies per-model pricing, and renders the table.

**Live mode** (`--live`) polls every 5 seconds with a 90-second overlap window to handle CloudWatch's ingestion delay, deduplicating events by ID so nothing gets double-counted. Memory stays flat in long sessions. Models first seen during a live session show `N/A` and you're asked for their price when you exit.

## Pricing

Prices are fetched from two AWS sources at startup and cached to disk for 24 hours at `~/.config/bedrock-lens/pricing_cache.json`, so subsequent runs skip the network fetch entirely. The cache is per-region.

**`AmazonBedrockFoundationModels` price list CSV**: the primary source for Anthropic/Claude models (including the latest 4.x releases), Cohere, AI21, and legacy models. Region-specific, using the standard on-demand Global rate rather than the geo-CRIS regional premium.

**`AmazonBedrock` Price List API**: covers all other providers: Meta (Llama), Mistral, DeepSeek, Google (Gemma), Amazon Nova, Amazon Titan (including embedding models), Nvidia, Qwen, and 50+ more. Prices are region-specific, on-demand (not batch) and update automatically. Pricing calls use the same `--profile` as everything else.

For any model not yet in either source (typically new releases in the days before AWS adds them to the catalogue), the tool prompts you to enter the price once and saves it to `~/.config/bedrock-lens/overrides.json`. The entry is removed automatically the next time the model appears in the live pricing data.

Token counts are always accurate for every model regardless of pricing status. They come directly from CloudWatch logs written by Bedrock itself. Unknown models show `N/A` for cost but token counts are never affected.

## Requirements

- Python 3.10+
- AWS credentials with:
  - `logs:FilterLogEvents` on your invocation log group
  - `bedrock:GetModelInvocationLoggingConfiguration` to find the log group and check logging health
  - `bedrock:ListFoundationModels` and `bedrock:ListInferenceProfiles` for live model discovery
  - `pricing:ListPriceLists`, `pricing:GetPriceListFileUrl` and `pricing:GetProducts` for live pricing
  - optional: `iam:GetRole` on the logging role, to detect a deleted role
- Bedrock model invocation logging enabled (run `--setup` if not)

`--setup` additionally needs `bedrock:PutModelInvocationLoggingConfiguration`, `logs:CreateLogGroup`, `logs:PutRetentionPolicy`, `sts:GetCallerIdentity`, and `iam:CreateRole`, `iam:GetRole`, `iam:GetRolePolicy`, `iam:PutRolePolicy`, `iam:PassRole` on `AmazonBedrockModelInvocationLoggingRole`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests use botocore's Stubber, so they need no AWS account. See [CHANGELOG.md](CHANGELOG.md) for release notes.
