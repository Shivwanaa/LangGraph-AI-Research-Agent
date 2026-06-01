from agents.oracle import oracle
from agents.state import AgentState
from langchain_core.agents import AgentAction
from tools.fetch import fetch_arxiv
from tools.final_answer import final_answer
from tools.rag import rag_search, rag_search_filter
from tools.web_search import web_search
tool_str_to_func = {
    "rag_search_filter": rag_search_filter,
    "rag_search": rag_search,
    "fetch_arxiv": fetch_arxiv,
    "web_search": web_search,
    "final_answer": final_answer,
}
def run_oracle(state: AgentState):
    print("\n=== ORACLE ===")
    print(f"Steps so far: {len(state['intermediate_steps'])}")
    out = oracle.invoke(state)
    if not out.tool_calls:
        print("No tool call returned")
        return {
            "intermediate_steps": [
                AgentAction(
                    tool="final_answer",
                    tool_input={},
                    log="TBD"
                )
            ]
        }
    tool_name = out.tool_calls[0]["name"]
    tool_args = out.tool_calls[0]["args"]
    print(f"Selected Tool: {tool_name}")
    print(f"Arguments: {tool_args}")
    action = AgentAction(
        tool=tool_name,
        tool_input=tool_args,
        log="TBD"
    )
    return {
        "intermediate_steps": [action]
    }


def router(state: AgentState):
    if not state["intermediate_steps"]:
        return "final_answer"

    return state["intermediate_steps"][-1].tool


def run_tool(state: AgentState):
    action = state["intermediate_steps"][-1]

    tool_name = action.tool
    tool_args = action.tool_input

    print(f"\n=== TOOL EXECUTION ===")
    print(f"{tool_name}({tool_args})")
    tool = tool_str_to_func[tool_name]
    result = tool.invoke(tool_args)
    new_action = AgentAction(
        tool=tool_name,
        tool_input=tool_args,
        log=str(result)
    )
    return {
        "intermediate_steps": [new_action]
    }
# from agents.oracle import oracle
# from langchain_core.agents import AgentAction
# from tools.fetch import fetch_arxiv
# from tools.final_answer import final_answer
# from tools.rag import rag_search,rag_search_filter
# from tools.web_search import web_search
# def run_oracle(state: list):
#     print("run_oracle")
#     print(f"intermediate_steps: {state['intermediate_steps']}")
#     out = oracle.invoke(state)
#     tool_name = out.tool_calls[0]["name"]
#     tool_args = out.tool_calls[0]["args"]
#     action_out = AgentAction(
#         tool=tool_name,
#         tool_input=tool_args,
#         log="TBD"
#     )
#     return {
#         "intermediate_steps": [action_out]
#     }

# def router(state: list):
#     # return the tool name to use
#     if isinstance(state["intermediate_steps"], list):
#         return state["intermediate_steps"][-1].tool
#     else:
#         # if we output bad format go to final answer
#         print("Router invalid format")
#         return "final_answer"
    
# tool_str_to_func = {
#     "rag_search_filter": rag_search_filter,
#     "rag_search": rag_search,
#     "fetch_arxiv": fetch_arxiv,
#     "web_search": web_search,
#     "final_answer": final_answer
# }

# def run_tool(state: list):
#     # use this as helper function so we repeat less code
#     tool_name = state["intermediate_steps"][-1].tool
#     tool_args = state["intermediate_steps"][-1].tool_input
#     print(f"{tool_name}.invoke(input={tool_args})")
#     # run tool
#     out = tool_str_to_func[tool_name].invoke(input=tool_args)
#     action_out = AgentAction(
#         tool=tool_name,
#         tool_input=tool_args,
#         log=str(out)
#     ) 
#     return {"intermediate_steps": [action_out]}