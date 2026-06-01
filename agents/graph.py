from langgraph.graph import StateGraph, END
from agents.state import AgentState
from agents.nodes import run_oracle, run_tool, router
from agents.oracle import tools
graph = StateGraph(AgentState)
graph.add_node("oracle", run_oracle)
graph.add_node("rag_search_filter", run_tool)
graph.add_node("rag_search", run_tool)
graph.add_node("fetch_arxiv", run_tool)
graph.add_node("web_search", run_tool)
graph.add_node("final_answer", run_tool)
graph.set_entry_point("oracle")
graph.add_conditional_edges(
    "oracle",
    router
)
for tool in tools:
    if tool.name != "final_answer":
        graph.add_edge(tool.name, "oracle")
graph.add_edge("final_answer", END)
runnable = graph.compile()