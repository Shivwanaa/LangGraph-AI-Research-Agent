from langchain_google_genai import ChatGoogleGenerativeAI
from tools.fetch import fetch_arxiv
from tools.final_answer import final_answer
from tools.rag import rag_search,rag_search_filter
from tools.web_search import web_search
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.agents import AgentAction, AgentFinish
system_prompt = """
If you have already used 3 tools in scratchpad, you MUST stop and call final_answer.

You are the oracle, the great AI decision maker.
Given the user's query you must decide what to do with it based on the
list of tools provided to you.

If you see that a tool has been used (in the scratchpad) with a particular
query, do NOT use that same tool with the same query again. Also, do NOT use
any tool more than twice (ie, if the tool appears in the scratchpad twice, do
not use it again).

You should aim to collect information from a diverse range of sources before
providing the answer to the user. Once you have collected plenty of information
to answer the user's question (stored in the scratchpad) use the final_answer
tool.
If you have already used 3 tools in scratchpad, you MUST stop and call final_answer.
"""

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    ("assistant", "scratchpad: {scratchpad}"),
])
tools=[
    rag_search_filter,
    rag_search,
    fetch_arxiv,
    web_search,
    final_answer
]

# define a function to transform intermediate_steps from list
# of AgentAction to scratchpad string
# def create_scratchpad(intermediate_steps: list[AgentAction]):
#     research_steps = []
#     for i, action in enumerate(intermediate_steps):
#         if action.log != "TBD":
#             # this was the ToolExecution
#             research_steps.append(
#                 f"Tool: {action.tool}, input: {action.tool_input}\n"
#                 f"Output: {action.log}"
#             )
#     return "\n---\n".join(research_steps)

def create_scratchpad(intermediate_steps: list[AgentAction]):
    research_steps = []

    for i, action in enumerate(intermediate_steps):

        if i >= 1:
            break   # 🚨 HARD STOP after 3 tool calls

        research_steps.append(
            f"Tool: {action.tool}, input: {action.tool_input}\n"
            f"Output: {action.log}"
        )

    return "\n---\n".join(research_steps)

oracle = (
    {
        "input": lambda x: x["input"],
        "chat_history": lambda x: x["chat_history"],
        "scratchpad": lambda x: create_scratchpad(
            intermediate_steps=x["intermediate_steps"]
        ),
    }
    | prompt
    | llm.bind_tools(tools)
)
