import json

from bedrock_lens import pricing


def _product(attrs, unit="1K tokens", usd="0.0000200000"):
    return json.dumps({
        "product": {"attributes": attrs},
        "terms": {"OnDemand": {"x": {"priceDimensions": {"y": {
            "unit": unit, "pricePerUnit": {"USD": usd}}}}}},
    })


TITAN_V2 = {"inferenceType": "Input tokens", "feature": "On-demand Inference",
            "usagetype": "USE1-TitanEmbeddingV2-Text-input-tokens",
            "titanModel": "TitanEmbeddingsV2-Text-input", "regionCode": "us-east-1"}
TITAN_V2_BATCH = {**TITAN_V2, "feature": "BatchInference",
                  "usagetype": "USE1-TitanEmbeddingV2-Text-input-tokens-batch"}
NOVA_IN = {"inferenceType": "Input tokens", "feature": "On-demand Inference",
           "model": "Nova Micro", "usagetype": "USE1-NovaMicro-input-tokens"}
NOVA_OUT = {**NOVA_IN, "inferenceType": "Output tokens", "usagetype": "USE1-NovaMicro-output-tokens"}
NOVA_BATCH = {**NOVA_IN, "feature": "Batch Inference", "usagetype": "USE1-NovaMicro-input-tokens-batch"}


def test_titan_key_from_usagetype():
    assert pricing._titan_key_from_usagetype("USE1-TitanEmbeddingV2-Text-input-tokens") == "TitanEmbeddingV2-Text"


def test_is_on_demand():
    assert pricing._is_on_demand(TITAN_V2)
    assert not pricing._is_on_demand(TITAN_V2_BATCH)
    assert not pricing._is_on_demand(NOVA_BATCH)
    assert not pricing._is_on_demand({"feature": "Provisioned Throughput Inference - 1 month"})


def test_fetch_products_handles_titan_embeddings_and_skips_batch(stubbed, monkeypatch):
    client, stub = stubbed("pricing", region="us-east-1")
    stub.add_response("get_products", {"PriceList": [
        _product(TITAN_V2_BATCH, usd="0.0000100000"),   # batch rate listed first
        _product(TITAN_V2),
        _product(NOVA_BATCH, usd="0.0000175000"),
        _product(NOVA_IN, usd="0.0000350000"),
        _product(NOVA_OUT, usd="0.0001400000"),
    ]})
    monkeypatch.setattr(pricing, "_pricing_client", lambda: client)

    prices = pricing._fetch_live_products("us-east-1")
    titan = prices[pricing._normalize("TitanEmbeddingV2-Text")]
    assert titan[:2] == (0.02, 0.0)                     # $0.02 / 1M, input only
    assert titan[4] == "Titan Text Embeddings V2"
    nova = prices[pricing._normalize("Nova Micro")]
    assert round(nova[0], 6) == 0.035 and round(nova[1], 6) == 0.14


def _load(monkeypatch, live):
    monkeypatch.setattr(pricing, "_live_sorted", sorted(live.items(), key=lambda x: -len(x[0])))
    monkeypatch.setattr(pricing, "_global_sorted", [])
    monkeypatch.setattr(pricing, "_overrides", {})


def test_lookup_maps_titan_model_ids(monkeypatch):
    _load(monkeypatch, {
        "titanembeddingv2text": (0.02, 0.0, 0.0, 0.0, "TitanEmbeddingsV2-Text"),
        "titanembeddingsg1text": (0.1, 0.0, 0.0, 0.0, "Titan Embeddings G1 Text"),
    })
    p = pricing.lookup("amazon.titan-embed-text-v2")
    assert not p.needs_pricing and p.input_per_1m == 0.02
    assert pricing.lookup("amazon.titan-embed-text-v1").input_per_1m == 0.1
    assert pricing.lookup("amazon.unknown-model").needs_pricing


def test_pricing_client_uses_the_session(monkeypatch):
    calls = []

    class Session:
        def client(self, name, region_name=None):
            calls.append((name, region_name))
            return "client"

    monkeypatch.setattr(pricing, "_session", Session())
    assert pricing._pricing_client() == "client"
    assert calls == [("pricing", "us-east-1")]


def test_stale_cache_version_is_ignored():
    pricing._PRICING_CACHE_PATH.write_text(json.dumps({"us-east-1": {
        "timestamp": 9e12, "live": {}, "global": {}}}))
    assert pricing._load_pricing_cache("us-east-1") is None
    pricing._save_pricing_cache("us-east-1", {"k": [1, 2, 0, 0, "n"]}, {})
    assert pricing._load_pricing_cache("us-east-1") is not None


def test_titan_key_needs_a_real_region_prefix_and_length():
    assert pricing._titan_key_from_usagetype("TitanEmbeddingV2-Text-input-tokens") == "TitanEmbeddingV2-Text"
    assert pricing._titan_key_from_usagetype("USE1-Text-input-tokens") == ""


def test_chat_model_without_output_price_stays_unpriced(stubbed, monkeypatch):
    client, stub = stubbed("pricing", region="us-east-1")
    stub.add_response("get_products", {"PriceList": [_product(NOVA_IN, usd="0.000035"), _product(TITAN_V2)]})
    monkeypatch.setattr(pricing, "_pricing_client", lambda: client)
    prices = pricing._fetch_live_products("us-east-1")
    assert pricing._normalize("Nova Micro") not in prices      # user will be asked
    assert pricing._normalize("TitanEmbeddingV2-Text") in prices


class _FakeBedrock:
    """list_foundation_models / list_inference_profiles for one region."""

    def __init__(self, names, profiles):
        self._names, self._profiles = names, profiles

    def list_foundation_models(self, **kwargs):
        return {"modelSummaries": [{"modelId": k, "modelName": v} for k, v in self._names.items()]}

    def list_inference_profiles(self, **kwargs):
        return {"inferenceProfileSummaries": [{"inferenceProfileId": p} for p in self._profiles]}


def test_each_region_keeps_its_own_rates(monkeypatch):
    from bedrock_lens import pricing
    for name in ("_overrides", "_model_names", "_cross_region_prefixes", "_live_sorted",
                 "_global_sorted", "_live_cache", "_global_cache"):
        monkeypatch.setattr(pricing, name, getattr(pricing, name))
    pricing._save_pricing_cache("us-east-1", {"novamicro": (1.0, 2.0, 0.0, 0.0, "Nova Micro")}, {})
    pricing._save_pricing_cache("eu-west-1", {"novamicro": (3.0, 4.0, 0.0, 0.0, "Nova Micro")}, {})

    pricing.init_pricing("us-east-1", _FakeBedrock({"a.one-v1": "One"}, ["us.a.one-v1"]))
    pricing.init_pricing("eu-west-1", _FakeBedrock({"b.two-v1": "Two"}, ["eu.b.two-v1"]), merge=True)

    assert pricing.lookup("amazon.nova-micro-v1", region="us-east-1").input_per_1m == 1.0
    assert pricing.lookup("amazon.nova-micro-v1", region="eu-west-1").input_per_1m == 3.0
    assert pricing.lookup("amazon.nova-micro-v1").input_per_1m == 3.0  # last loaded, as before
    # Names and cross-region prefixes of both regions are kept.
    assert set(pricing.get_cross_region_prefixes()) == {"us.", "eu."}
    assert pricing.get_model_display_name("a.one-v1") == "One"
    assert pricing.get_model_display_name("b.two-v1") == "Two"


def test_without_merge_names_and_prefixes_are_replaced(monkeypatch):
    from bedrock_lens import pricing
    for name in ("_overrides", "_model_names", "_cross_region_prefixes", "_live_sorted",
                 "_global_sorted", "_live_cache", "_global_cache"):
        monkeypatch.setattr(pricing, name, getattr(pricing, name))
    pricing._save_pricing_cache("us-east-1", {}, {})
    pricing.init_pricing("us-east-1", _FakeBedrock({"a.one-v1": "One"}, ["us.a.one-v1"]))
    pricing.init_pricing("us-east-1", _FakeBedrock({}, ["eu.b.two-v1"]))
    assert pricing.get_cross_region_prefixes() == ("eu.",)
