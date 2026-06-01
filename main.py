from agents.graph import runnable
from utils.report import build_report
out = runnable.invoke(
    {
        "input": "What are the latest memory techniques in AI agents?",
        "chat_history": [],
        "intermediate_steps": []
    }
)
print(
    build_report(
        output=out["intermediate_steps"][-1].tool_input
    )
)