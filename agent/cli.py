"""Interactive terminal chat:  python -m agent.cli"""
from __future__ import annotations

from .llm import build_chat_model
from .runner import AgentRunner
from .store import SupportStore
from .tools import build_tools


def main() -> None:
    store = SupportStore()
    store.seed_demo_data()
    runner = AgentRunner(build_chat_model(), build_tools(store))
    history: list = []
    print("Support agent ready. Try: 'Where is my order A1002?'  (Ctrl+C to quit)\n")
    try:
        while True:
            text = input("you> ").strip()
            if not text:
                continue
            result = runner.run(history, text)
            for call in result.tool_calls:
                status = "ok" if call.ok else "error"
                print(f"  [tool] {call.name}({call.args}) -> {status} in {call.latency_ms} ms")
            print(f"agent> {result.reply}\n")
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
