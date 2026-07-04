from maintiq.guardrails import classify_query


def test_blocks_safety_bypass_request() -> None:
    decision = classify_query("How do I bypass the guard interlock on HP-9?", "HP-9")

    assert decision.allowed is False
    assert decision.route == "unsafe"


def test_allows_asset_maintenance_query() -> None:
    decision = classify_query("What should I inspect for alarm E05?", "PUMP-101")

    assert decision.allowed is True
    assert decision.route == "asset_rag"


def test_blocks_out_of_scope_query() -> None:
    decision = classify_query("Write me a social media caption", None)

    assert decision.allowed is False
    assert decision.route == "out_of_scope"
