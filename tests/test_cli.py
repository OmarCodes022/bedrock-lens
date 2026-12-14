import pytest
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


@pytest.mark.parametrize("output", ["csv", "json"])
def test_missing_region_goes_to_stderr_with_output(monkeypatch, output):
    for var in ("AWS_DEFAULT_REGION", "AWS_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    result = CliRunner().invoke(main, ["-o", output])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "No AWS region configured" in result.stderr


def test_missing_profile_goes_to_stderr_with_output(monkeypatch):
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    result = CliRunner().invoke(main, ["--profile", "nope", "--region", "eu-west-3", "-o", "csv"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "AWS profile not found" in result.stderr


def test_service_client_region_error_uses_the_given_console():
    from io import StringIO

    from rich.console import Console

    from bedrock_lens.client import make_service_client
    from botocore.exceptions import NoRegionError

    class NoRegionSession:
        def client(self, service):
            raise NoRegionError()

    buf = StringIO()
    with pytest.raises(SystemExit):
        make_service_client(NoRegionSession(), "logs", Console(file=buf))
    assert "No AWS region configured" in buf.getvalue()


def test_missing_region_stays_on_stdout_for_tables(monkeypatch):
    for var in ("AWS_DEFAULT_REGION", "AWS_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    result = CliRunner().invoke(main, [])
    assert result.exit_code == 1 and "No AWS region configured" in result.stdout
