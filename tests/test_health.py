from bedrock_lens import health

ROLE = "arn:aws:iam::123456789012:role/AmazonBedrockCloudWatchLogsRole"
GOOD = {"cloudWatchConfig": {"logGroupName": "g", "roleArn": ROLE},
        "textDataDeliveryEnabled": True, "embeddingDataDeliveryEnabled": True}


def test_unreadable_config_says_nothing():
    assert health.diagnose(None) == []


def test_logging_off():
    (problem,) = health.diagnose({}, region="eu-west-3")
    assert "not enabled in eu-west-3" in problem


def test_missing_role_is_detected(stubbed):
    iam, stub = stubbed("iam", region="us-east-1")
    stub.add_client_error("get_role", "NoSuchEntity", expected_params={
        "RoleName": "AmazonBedrockCloudWatchLogsRole"})
    (problem,) = health.diagnose(GOOD, iam)
    assert "no longer exists" in problem


def test_unknown_role_state_is_not_reported(stubbed):
    iam, stub = stubbed("iam", region="us-east-1")
    stub.add_client_error("get_role", "AccessDenied")
    assert health.diagnose(GOOD, iam) == []


def test_embeddings_off_is_reported():
    problems = health.diagnose({**GOOD, "embeddingDataDeliveryEnabled": False})
    assert len(problems) == 1 and "embedding" in problems[0].lower()


def test_read_logging_config(stubbed):
    bedrock, stub = stubbed("bedrock")
    stub.add_response("get_model_invocation_logging_configuration", {})
    assert health.read_logging_config(bedrock) == {}
    stub.add_client_error("get_model_invocation_logging_configuration", "AccessDeniedException")
    assert health.read_logging_config(bedrock) is None


def test_expired_credentials_are_not_swallowed(stubbed):
    import pytest
    from botocore.exceptions import ClientError
    bedrock, stub = stubbed("bedrock")
    stub.add_client_error("get_model_invocation_logging_configuration", "ExpiredTokenException")
    with pytest.raises(ClientError):
        health.read_logging_config(bedrock)
