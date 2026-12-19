import pytest
from pydantic import ValidationError


def test_lookup_order_hides_pii(tools):
    order = tools["lookup_order"].invoke({"order_id": "a1001"})
    assert order["order_id"] == "A1001" and order["status"] == "delivered"
    assert "email" not in order


def test_lookup_unknown_order(tools):
    assert "error" in tools["lookup_order"].invoke({"order_id": "Z9999"})


def test_track_shipment_returns_events(tools):
    out = tools["track_shipment"].invoke({"order_id": "A1002"})
    assert out["status"] == "shipped" and out["eta"] == "2026-06-17"
    assert [e["event"] for e in out["events"]] == ["Shipped", "In transit"]


@pytest.mark.parametrize(
    ("order_id", "reason", "eligible", "amount"),
    [
        ("A1001", "damaged", True, 2499.0),          # delivered 5 days ago, full refund
        ("A1001", "changed_mind", True, 2249.1),     # 10% restocking fee
        ("A1003", "defective", False, None),         # outside 30-day window
        ("A1002", "damaged", False, None),           # not delivered yet
    ],
)
def test_refund_eligibility_rules(tools, order_id, reason, eligible, amount):
    out = tools["check_refund_eligibility"].invoke({"order_id": order_id, "reason": reason})
    assert out["eligible"] is eligible
    if amount is not None:
        assert out["max_amount_inr"] == amount


def test_issue_refund_enforces_limits_and_prevents_duplicates(tools):
    too_much = tools["issue_refund"].invoke({"order_id": "A1001", "amount_inr": 5000, "reason": "damaged"})
    assert too_much["status"] == "rejected"
    ok = tools["issue_refund"].invoke({"order_id": "A1001", "amount_inr": 2499, "reason": "damaged"})
    assert ok["status"] == "issued"
    again = tools["issue_refund"].invoke({"order_id": "A1001", "amount_inr": 100, "reason": "damaged"})
    assert again["status"] == "rejected" and "already" in again["reason"]


def test_large_refund_requires_human_approval(tools, store):
    out = tools["issue_refund"].invoke({"order_id": "A1005", "amount_inr": 74999, "reason": "defective"})
    assert out["status"] == "pending_approval"
    assert store.tickets()[0]["priority"] == "high"


def test_tool_schema_rejects_invalid_reason(tools):
    with pytest.raises(ValidationError):
        tools["check_refund_eligibility"].invoke({"order_id": "A1001", "reason": "because"})


def test_create_ticket(tools, store):
    t = tools["create_support_ticket"].invoke({"summary": "Customer wants a human", "priority": "low"})
    assert t["ticket_id"].startswith("T-") and store.tickets()[0]["status"] == "open"
