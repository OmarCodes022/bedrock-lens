import json

import pytest
from botocore.stub import ANY

from bedrock_lens import setup_cmd
from conftest import FakeSession

ACCOUNT = "123456789012"
NEW_ROLE = f"arn:aws:iam::{ACCOUNT}:role/{setup_cmd.ROLE_NAME}"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(setup_cmd.time, "sleep", lambda s: None)


def test_merge_keeps_unrelated_settings():
    existing = {
        "s3Config": {"bucketName": "b", "keyPrefix": "p"},
        "cloudWatchConfig": {"logGroupName": "old", "roleArn": "r",
                             "largeDataDeliveryS3Config": {"bucketName": "big"}},
        "videoDataDeliveryEnabled": True,
        "imageDataDeliveryEnabled": True,
        "textDataDeliveryEnabled": False,
    }
    merged = setup_cmd.merged_logging_config(existing, "new", NEW_ROLE)
    assert merged["s3Config"] == existing["s3Config"]
    assert merged["videoDataDeliveryEnabled"] is True
    assert merged["imageDataDeliveryEnabled"] is True
    assert merged["textDataDeliveryEnabled"] and merged["embeddingDataDeliveryEnabled"]
    assert merged["cloudWatchConfig"] == {"logGroupName": "new", "roleArn": NEW_ROLE,
                                          "largeDataDeliveryS3Config": {"bucketName": "big"}}
    assert existing["cloudWatchConfig"]["logGroupName"] == "old"  # input untouched


def _clients(stubbed):
    out = {}
    for name in ("bedrock", "logs", "iam", "sts"):
        out[name] = stubbed(name)
    out["sts"][1].add_response("get_caller_identity",
                               {"Account": ACCOUNT, "UserId": "AIDAEXAMPLE", "Arn": f"arn:aws:iam::{ACCOUNT}:user/test"})
    return out


def _session(clients):
    return FakeSession(**{name: c for name, (c, _) in clients.items()})


def test_repairs_missing_role_and_keeps_video(stubbed):
    c = _clients(stubbed)
    existing = {"cloudWatchConfig": {"logGroupName": "/aws/bedrock/model-invocations",
                                     "roleArn": f"arn:aws:iam::{ACCOUNT}:role/Gone"},
                "textDataDeliveryEnabled": True, "embeddingDataDeliveryEnabled": True,
                "videoDataDeliveryEnabled": True}
    bed, logs, iam = c["bedrock"][1], c["logs"][1], c["iam"][1]
    bed.add_response("get_model_invocation_logging_configuration", {"loggingConfig": existing})
    iam.add_client_error("get_role", "NoSuchEntity")
    logs.add_client_error("create_log_group", "ResourceAlreadyExistsException")
    iam.add_response("create_role", {"Role": {
        "Path": "/", "RoleName": setup_cmd.ROLE_NAME, "RoleId": "AROAEXAMPLEID123456",
        "Arn": NEW_ROLE, "CreateDate": "2026-01-01T00:00:00Z"}}, {
        "RoleName": setup_cmd.ROLE_NAME, "AssumeRolePolicyDocument": ANY, "Description": ANY})
    iam.add_client_error("get_role_policy", "NoSuchEntity")
    iam.add_response("put_role_policy", {}, {
        "RoleName": setup_cmd.ROLE_NAME, "PolicyName": setup_cmd.POLICY_NAME, "PolicyDocument": ANY})
    # first attempt: role not yet visible to Bedrock, then success
    bed.add_client_error("put_model_invocation_logging_configuration", "ValidationException")
    expected = setup_cmd.merged_logging_config(existing, existing["cloudWatchConfig"]["logGroupName"], NEW_ROLE)
    bed.add_response("put_model_invocation_logging_configuration", {}, {"loggingConfig": expected})

    assert setup_cmd.run_setup(_session(c), assume_yes=True) is True
    assert expected["videoDataDeliveryEnabled"] is True


def test_healthy_setup_changes_nothing(stubbed):
    c = _clients(stubbed)
    role = f"arn:aws:iam::{ACCOUNT}:role/Existing"
    c["bedrock"][1].add_response("get_model_invocation_logging_configuration", {"loggingConfig": {
        "cloudWatchConfig": {"logGroupName": "/g", "roleArn": role},
        "textDataDeliveryEnabled": True, "embeddingDataDeliveryEnabled": True}})
    c["iam"][1].add_response("get_role", {"Role": {
        "Path": "/", "RoleName": "Existing", "RoleId": "AROAEXAMPLEID123456",
        "Arn": role, "CreateDate": "2026-01-01T00:00:00Z"}})
    c["logs"][1].add_response("put_retention_policy", {}, {"logGroupName": "/g", "retentionInDays": 30})
    assert setup_cmd.run_setup(_session(c), retention=30, assume_yes=True) is True


def test_unreadable_config_aborts_without_writing(stubbed):
    c = _clients(stubbed)
    c["bedrock"][1].add_client_error("get_model_invocation_logging_configuration", "AccessDeniedException")
    assert setup_cmd.run_setup(_session(c), assume_yes=True) is False


def test_declining_changes_nothing(stubbed, monkeypatch):
    c = _clients(stubbed)
    c["bedrock"][1].add_response("get_model_invocation_logging_configuration", {})
    monkeypatch.setattr(setup_cmd.click, "confirm", lambda *a, **k: False)
    assert setup_cmd.run_setup(_session(c)) is False


def _role(arn=NEW_ROLE, trust=True):
    doc = setup_cmd.trust_policy(ACCOUNT) if trust else {"Version": "2012-10-17", "Statement": []}
    return {"Role": {"Path": "/", "RoleName": setup_cmd.ROLE_NAME, "RoleId": "AROAEXAMPLEID123456",
                     "Arn": arn, "CreateDate": "2026-01-01T00:00:00Z",
                     "AssumeRolePolicyDocument": json.dumps(doc)}}


def test_role_policy_is_extended_not_replaced(stubbed):
    iam, stub = stubbed("iam")
    stub.add_client_error("create_role", "EntityAlreadyExists")
    stub.add_response("get_role", _role())
    other = setup_cmd.log_group_arn(ACCOUNT, "/other")
    existing = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents"], "Resource": other},
        {"Effect": "Allow", "Action": "s3:PutObject", "Resource": "arn:aws:s3:::bigdata/*"},
        {"Effect": "Deny", "Action": "logs:*", "Resource": "arn:aws:logs:*:*:log-group:/secret:*"},
    ]}
    stub.add_response("get_role_policy", {"RoleName": setup_cmd.ROLE_NAME,
        "PolicyName": setup_cmd.POLICY_NAME, "PolicyDocument": json.dumps(existing)})
    new = setup_cmd.log_group_arn(ACCOUNT, "/new")
    want = json.loads(json.dumps(existing))
    want["Statement"][0]["Resource"] = [other, new]
    stub.add_response("put_role_policy", {}, {"RoleName": setup_cmd.ROLE_NAME,
        "PolicyName": setup_cmd.POLICY_NAME, "PolicyDocument": json.dumps(want)})
    assert setup_cmd._ensure_role(iam, ACCOUNT, "/new") == NEW_ROLE


def test_policy_without_logs_statement_gets_one_appended():
    doc = {"Version": "2012-10-17", "Statement": {"Effect": "Allow", "Action": "s3:PutObject", "Resource": "*"}}
    out = setup_cmd._add_log_group_to_policy(doc, "arn:x")
    assert out["Statement"][0] == doc["Statement"]
    assert out["Statement"][1]["Resource"] == ["arn:x"]


def test_flag_only_change_needs_no_iam_writes(stubbed):
    c = _clients(stubbed)
    role = f"arn:aws:iam::{ACCOUNT}:role/{setup_cmd.ROLE_NAME}"
    existing = {"cloudWatchConfig": {"logGroupName": "/g", "roleArn": role},
                "textDataDeliveryEnabled": True, "embeddingDataDeliveryEnabled": False}
    c["bedrock"][1].add_response("get_model_invocation_logging_configuration", {"loggingConfig": existing})
    c["iam"][1].add_response("get_role", _role(role))
    c["logs"][1].add_client_error("create_log_group", "ResourceAlreadyExistsException")
    c["bedrock"][1].add_response("put_model_invocation_logging_configuration", {},
        {"loggingConfig": setup_cmd.merged_logging_config(existing, "/g", role)})
    # no create_role / put_role_policy stubbed: any IAM write would fail the test
    assert setup_cmd.run_setup(_session(c), assume_yes=True) is True


def test_existing_role_without_bedrock_trust_is_flagged():
    assert setup_cmd._trusts_bedrock(_role()["Role"])
    assert not setup_cmd._trusts_bedrock(_role(trust=False)["Role"])


def test_trust_policy_is_scoped_to_account():
    cond = setup_cmd.trust_policy(ACCOUNT)["Statement"][0]["Condition"]
    assert cond == {"StringEquals": {"aws:SourceAccount": ACCOUNT}}
