from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.messages import BaseMessage
from typing import TypedDict, Annotated, List, Union
import operator
class AgentState(TypedDict):
    input: str
    chat_history: list[BaseMessage]
    intermediate_steps: Annotated[list[tuple[AgentAction, str]], operator.add]

