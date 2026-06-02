# import streamlit as st
# from agents.graph import runnable
# from utils.report import build_report

# st.set_page_config(page_title="Research Agent", layout="wide")
# st.title("🧠 AI Research Agent")

# # session state
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # render chat history
# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])

# # input box
# query = st.chat_input("Ask your research question...")

# if query:
#     # save + show user message
#     st.session_state.messages.append({"role": "user", "content": query})
#     with st.chat_message("user"):
#         st.markdown(query)

#     # convert chat history into usable format
#     chat_history = [
#         (m["role"], m["content"]) for m in st.session_state.messages
#     ]

#     # run agent
#     with st.chat_message("assistant"):
#         with st.spinner("Thinking... 🤔"):

#             result = runnable.invoke({
#                 "input": query,
#                 "chat_history": chat_history,
#                 "intermediate_steps": []
#             })

#             # -----------------------------
#             # SAFE OUTPUT EXTRACTION
#             # -----------------------------
#             if isinstance(result, dict):
#                 raw_output = result.get("output", "")
#                 steps = result.get("intermediate_steps", [])

#                 # fallback safe report build
#                 if steps:
#                     last_tool_output = steps[-1][1] if isinstance(steps[-1], tuple) else str(steps[-1])
#                 else:
#                     last_tool_output = raw_output

#                 answer = build_report(
#                     output=raw_output or last_tool_output
#                 )
#             else:
#                 answer = str(result)

#             st.markdown(answer)

#     # save assistant message
#     st.session_state.messages.append({
#         "role": "assistant",
#         "content": answer
#     })

import streamlit as st
from agents.graph import runnable
from langchain_core.agents import AgentAction
from langchain_core.messages import HumanMessage, AIMessage
from utils.report import build_report

st.set_page_config(page_title="Research Agent", layout="wide")
st.title("🧠 AI Research Agent")

# session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# input box
query = st.chat_input("Ask your research question...")

if query:
    # save + show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # convert chat history to LangChain message objects
    # exclude the just-added user message to avoid duplication in history
    chat_history = []
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            chat_history.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            chat_history.append(AIMessage(content=m["content"]))

    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):

            result = runnable.invoke({
                "input": query,
                "chat_history": chat_history,
                "intermediate_steps": []
            })

            answer = None
            steps: list[AgentAction] = result.get("intermediate_steps", [])

            # walk backwards to find completed final_answer action
            for action in reversed(steps):
                if action.tool == "final_answer" and action.log != "TBD":
                    raw = action.log  # dict if nodes.py fix applied, else string

                    if isinstance(raw, dict):
                        # nodes.py preserves dict for final_answer — clean path
                        answer = build_report(output=raw)
                    else:
                        # nodes.py still stringifies — try parsing back to dict
                        import ast
                        try:
                            output_dict = ast.literal_eval(raw)
                            if isinstance(output_dict, dict):
                                answer = build_report(output=output_dict)
                            else:
                                answer = raw
                        except (ValueError, SyntaxError):
                            answer = raw
                    break

            # fallback: last completed non-final_answer step — show raw log
            if not answer:
                for action in reversed(steps):
                    if action.log != "TBD":
                        answer = str(action.log)
                        break

            # last resort
            if not answer:
                answer = "Sorry, I couldn't generate a response. Please try again."

            st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })