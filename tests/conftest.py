import boto3
import pytest
from botocore.stub import Stubber


class FakeSession:
    """Stands in for boto3.Session: hands out pre-built (stubbed) clients."""

    def __init__(self, region="eu-west-3", **clients):
        self.region_name = region
        self._clients = clients

    def client(self, service, **kwargs):
        return self._clients[service]


@pytest.fixture
def stubbed():
    """Factory: stubbed("logs") -> (client, stubber). All stubs are verified at teardown."""
    made = []

    def make(service, region="eu-west-3"):
        client = boto3.client(
            service, region_name=region,
            aws_access_key_id="test", aws_secret_access_key="test",
        )
        stub = Stubber(client)
        stub.activate()
        made.append(stub)
        return client, stub

    yield make
    for stub in made:
        stub.assert_no_pending_responses()
        stub.deactivate()


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Keep tests away from the real ~/.config/bedrock-lens files."""
    from bedrock_lens import pricing
    monkeypatch.setattr(pricing, "OVERRIDES_PATH", tmp_path / "overrides.json")
    monkeypatch.setattr(pricing, "_PRICING_CACHE_PATH", tmp_path / "pricing_cache.json")
    monkeypatch.setattr(pricing, "_region_tables", {})


# Nova Micro: $1.00 per 1M input tokens, $2.00 per 1M output tokens (round numbers for easy maths).
NOVA = "amazon.nova-micro-v1"


@pytest.fixture
def priced(monkeypatch):
    """Known prices for Nova Micro only; every other model is unpriced."""
    from bedrock_lens import pricing
    monkeypatch.setattr(pricing, "_live_sorted", [("novamicro", (1.0, 2.0, 0.0, 0.0, "Nova Micro"))])
    monkeypatch.setattr(pricing, "_global_sorted", [])
    monkeypatch.setattr(pricing, "_overrides", {})
    monkeypatch.setattr(pricing, "_cross_region_prefixes", ("us.", "eu.", "global."))


@pytest.fixture
def paris():
    """Run the test with TZ=Europe/Paris (DST changes on 2026-03-29 and 2026-10-25)."""
    import os
    import time
    old = os.environ.get("TZ")
    os.environ["TZ"] = "Europe/Paris"
    time.tzset()
    yield
    if old is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = old
    time.tzset()
