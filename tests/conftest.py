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
