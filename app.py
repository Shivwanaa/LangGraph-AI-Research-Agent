import streamlit as st
from agents.graph import runnable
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

    # convert chat history into usable format
    chat_history = [
        (m["role"], m["content"]) for m in st.session_state.messages
    ]

    # run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):

            result = runnable.invoke({
                "input": query,
                "chat_history": chat_history,
                "intermediate_steps": []
            })

            # -----------------------------
            # SAFE OUTPUT EXTRACTION
            # -----------------------------
            if isinstance(result, dict):
                raw_output = result.get("output", "")
                steps = result.get("intermediate_steps", [])

                # fallback safe report build
                if steps:
                    last_tool_output = steps[-1][1] if isinstance(steps[-1], tuple) else str(steps[-1])
                else:
                    last_tool_output = raw_output

                answer = build_report(
                    output=raw_output or last_tool_output
                )
            else:
                answer = str(result)

            st.markdown(answer)

    # save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })