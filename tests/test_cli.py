from click.testing import CliRunner

from bedrock_lens import __version__
from bedrock_lens.cli import main


def test_version():
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0 and __version__ in result.output


def test_bad_since_is_a_usage_error():
    result = CliRunner().invoke(main, ["--since", "0m", "--region", "eu-west-3"])
    assert result.exit_code == 2 and "greater than zero" in result.output


def test_negative_retention_rejected():
    result = CliRunner().invoke(main, ["--setup", "--retention", "-1"])
    assert result.exit_code == 2


def test_no_credentials_is_friendly(monkeypatch):
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    result = CliRunner().invoke(main, ["--region", "eu-west-3"])
    assert result.exit_code == 1
    assert "No usable AWS credentials" in result.output
    assert "Traceback" not in result.output
