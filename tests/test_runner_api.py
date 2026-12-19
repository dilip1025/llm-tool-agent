from conftest import ScriptedChatModel, tool_call
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent.api import create_app
from agent.memory import approx_tokens, trim_history
from agent.runner import AgentRunner
from agent.tools import build_tools


def test_refund_workflow_end_to_end(store):
    llm = ScriptedChatModel(responses=[
        tool_call("check_refund_eligibility", {"order_id": "A1001", "reason": "damaged"}, "c1"),
        AIMessage("You're eligible for a full refund of INR 2499. Shall I go ahead?"),
        tool_call("issue_refund", {"order_id": "A1001", "amount_inr": 2499, "reason": "damaged"}, "c2"),
        AIMessage("Done! Your refund has been issued."),
    ])
    runner = AgentRunner(llm, build_tools(store))
    history = []

    first = runner.run(history, "My earbuds from order A1001 arrived damaged")
    assert [c.name for c in first.tool_calls] == ["check_refund_eligibility"]
    assert first.tool_calls[0].output["max_amount_inr"] == 2499.0
    assert "2499" in first.reply and first.steps == 2

    second = runner.run(history, "Yes please")
    assert second.tool_calls[0].output["status"] == "issued"
    assert store.refunds_for("A1001")[0]["amount"] == 2499.0

    # The model always sees the system prompt, and tool results are paired with their calls.
    sent = llm.received[-1]
    assert isinstance(sent[0], SystemMessage)
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "c2" for m in sent)


def test_tool_errors_are_returned_to_the_model_not_raised(store):
    llm = ScriptedChatModel(responses=[
        tool_call("check_refund_eligibility", {"order_id": "A1001", "reason": "bogus"}),
        tool_call("does_not_exist", {}, "c2"),
        AIMessage("Sorry, let me open a ticket."),
    ])
    result = AgentRunner(llm, build_tools(store)).run([], "refund please")
    assert [c.ok for c in result.tool_calls] == [False, False]
    assert "ValidationError" in result.tool_calls[0].output["error"]
    assert "Unknown tool" in result.tool_calls[1].output["error"]
    assert result.reply.startswith("Sorry")


def test_max_steps_stops_tool_loops(store):
    llm = ScriptedChatModel(responses=[tool_call("lookup_order", {"order_id": "A1001"}, f"c{i}") for i in range(10)])
    result = AgentRunner(llm, build_tools(store), max_steps=3).run([], "loop forever")
    assert result.stopped_early and result.steps == 3 and len(result.tool_calls) == 3


def test_history_trimming_keeps_budget_and_starts_on_human():
    history = []
    for i in range(30):
        history += [HumanMessage(f"question {i} " + "x" * 200), AIMessage(f"answer {i} " + "y" * 200)]
    trimmed = trim_history(history, max_tokens=500)
    assert approx_tokens(trimmed) <= 500
    assert isinstance(trimmed[0], HumanMessage)
    assert trimmed[-1] is history[-1]
    assert len(trimmed) < len(history)


def test_trimming_reduces_tokens_sent_in_long_sessions(store):
    replies = [AIMessage(f"reply {i} " + "z" * 400) for i in range(25)]
    llm = ScriptedChatModel(responses=list(replies))
    runner = AgentRunner(llm, build_tools(store), max_history_tokens=800)
    history = []
    for i in range(25):
        runner.run(history, f"message {i} " + "w" * 400)
    assert approx_tokens(llm.received[-1]) < approx_tokens(history) / 4


def test_api_chat_session_flow(store):
    llm = ScriptedChatModel(responses=[
        tool_call("track_shipment", {"order_id": "A1002"}),
        AIMessage("Your smartwatch is in transit and should arrive on 2026-06-17."),
        AIMessage("You're welcome!"),
    ])
    with TestClient(create_app(lambda: llm, store)) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert len(client.get("/tools").json()) == 5
        r = client.post("/chat", json={"message": "Where is order A1002?"}).json()
        assert r["tool_calls"][0]["name"] == "track_shipment" and "2026-06-17" in r["reply"]
        sid = r["session_id"]
        r2 = client.post("/chat", json={"message": "thanks", "session_id": sid}).json()
        assert r2["session_id"] == sid
        assert len(client.get(f"/sessions/{sid}").json()) == 6
        assert client.delete(f"/sessions/{sid}").status_code == 200
        assert client.get(f"/sessions/{sid}").status_code == 404
        assert client.post("/chat", json={"message": ""}).status_code == 422
