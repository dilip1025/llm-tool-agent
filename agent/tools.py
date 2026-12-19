"""The agent's five tools, grouped into three workflows:

* Order tracking:  lookup_order, track_shipment
* Refunds:         check_refund_eligibility, issue_refund
* Escalation:      create_support_ticket

Business rules live here, not in the prompt. The model can ask for a refund, but
it cannot exceed the eligible amount or bypass the human-approval threshold:
those checks are deterministic code.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from langchain_core.tools import BaseTool, tool

from .store import SupportStore

REFUND_WINDOW_DAYS = 30
APPROVAL_THRESHOLD_INR = 10_000
FULL_REFUND_REASONS = {"damaged", "defective", "wrong_item", "not_as_described"}
RESTOCKING_FEE = 0.10  # applied to change-of-mind returns

RefundReason = Literal["damaged", "defective", "wrong_item", "not_as_described", "changed_mind"]


def refund_eligibility(store: SupportStore, order_id: str, reason: str) -> dict:
    order = store.get_order(order_id)
    if not order:
        return {"eligible": False, "reason": f"Order {order_id} not found."}
    if any(r["status"] in {"issued", "pending_approval"} for r in store.refunds_for(order_id)):
        return {"eligible": False, "reason": "A refund already exists for this order."}
    if order["status"] != "delivered":
        return {"eligible": False, "reason": f"Order is '{order['status']}'; only delivered orders can be refunded. "
                                              "Undelivered orders should be cancelled instead."}
    days = (store.today - date.fromisoformat(order["delivered_on"])).days
    if days > REFUND_WINDOW_DAYS:
        return {"eligible": False, "reason": f"Delivered {days} days ago; the refund window is {REFUND_WINDOW_DAYS} days."}
    rate = 1.0 if reason in FULL_REFUND_REASONS else 1.0 - RESTOCKING_FEE
    amount = round(order["total"] * rate, 2)
    return {
        "eligible": True,
        "max_amount_inr": amount,
        "days_since_delivery": days,
        "requires_human_approval": amount > APPROVAL_THRESHOLD_INR,
        "policy": "full refund" if rate == 1.0 else f"{int(RESTOCKING_FEE * 100)}% restocking fee for change of mind",
    }


def build_tools(store: SupportStore) -> list[BaseTool]:
    @tool
    def lookup_order(order_id: str) -> dict:
        """Look up an order by ID (e.g. A1001). Returns status, items, total in INR, dates and carrier."""
        order = store.get_order(order_id)
        if not order:
            return {"error": f"Order {order_id} not found. Ask the customer to double-check the ID."}
        order.pop("email", None)  # never expose PII the model doesn't need
        return order

    @tool
    def track_shipment(order_id: str) -> dict:
        """Get the shipment tracking history and expected delivery date for an order."""
        order = store.get_order(order_id)
        if not order:
            return {"error": f"Order {order_id} not found."}
        return {"order_id": order["order_id"], "status": order["status"], "carrier": order["carrier"],
                "eta": order["eta"], "events": store.shipment_events(order_id)}

    @tool
    def check_refund_eligibility(order_id: str, reason: RefundReason) -> dict:
        """Check whether an order can be refunded and the maximum refund amount. Always call before issue_refund."""
        return refund_eligibility(store, order_id, reason)

    @tool
    def issue_refund(order_id: str, amount_inr: float, reason: RefundReason) -> dict:
        """Issue a refund. Amount must not exceed the eligible amount. Refunds above the approval
        threshold are queued for a human and a high-priority ticket is opened automatically."""
        check = refund_eligibility(store, order_id, reason)
        if not check["eligible"]:
            return {"status": "rejected", "reason": check["reason"]}
        if amount_inr <= 0 or amount_inr > check["max_amount_inr"]:
            return {"status": "rejected", "reason": f"Amount must be between 0 and {check['max_amount_inr']} INR."}
        if amount_inr > APPROVAL_THRESHOLD_INR:
            refund = store.create_refund(order_id, amount_inr, reason, "pending_approval")
            ticket = store.create_ticket(f"Approve refund {refund['refund_id']} of INR {amount_inr} ({reason})",
                                         "high", order_id)
            return {"status": "pending_approval", "refund": refund, "ticket_id": ticket["ticket_id"]}
        return {"status": "issued", "refund": store.create_refund(order_id, amount_inr, reason, "issued"),
                "note": "Refund reaches the original payment method in 5-7 business days."}

    @tool
    def create_support_ticket(summary: str, priority: Literal["low", "medium", "high"] = "medium",
                              order_id: str | None = None) -> dict:
        """Escalate to a human agent when the request is outside policy, the customer asks for a human,
        or a tool keeps failing. Write a one-sentence summary of the issue."""
        return store.create_ticket(summary, priority, order_id)

    return [lookup_order, track_shipment, check_refund_eligibility, issue_refund, create_support_ticket]
