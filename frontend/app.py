import asyncio
import sys
from pathlib import Path
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

# Ensure project root is on sys.path when invoked via `streamlit run frontend/app.py`

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import build_chat_config
from backend.database import load_thread_titles, retrieve_all_thread, save_thread_title
from backend.graph import (
    UPLOADS_DIR,
    _extract_text,
    chat_stream_sync,
    generate_title,
    load_conversation as load_async_conversation,
)


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(st.session_state["thread_id"])
    st.session_state["message_history"] = []


def add_thread(thread_id):
    tid = str(thread_id)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(tid)


if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = list(asyncio.run(retrieve_all_thread()))

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = asyncio.run(load_thread_titles())

add_thread(st.session_state["thread_id"])

# Sidebar UI
st.sidebar.title("Chat History")

if st.sidebar.button("New Chat"):
    reset_chat()

uploaded_file = st.sidebar.file_uploader(
    "Upload a document",
    type=["txt", "md", "py", "json", "csv", "log"],
)
if uploaded_file is not None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = UPLOADS_DIR / Path(uploaded_file.name).name
    target_path.write_bytes(uploaded_file.getvalue())
    st.sidebar.success(f"Uploaded `{target_path.name}`")

st.sidebar.header("Recent Chats")

for thread_id in st.session_state["chat_threads"][::-1]:
    title = st.session_state["thread_titles"].get(str(thread_id)) or "New Chat"
    if st.sidebar.button(title, key=str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = asyncio.run(load_async_conversation(thread_id))

        temp_messages = []
        for message in messages:
            if isinstance(message, HumanMessage):
                temp_messages.append({"role": "user", "content": _extract_text(message.content)})
            elif isinstance(message, AIMessage):
                text = _extract_text(message.content)
                if text:
                    temp_messages.append({"role": "assistant", "content": text})
        st.session_state["message_history"] = temp_messages

# Loading the conversation history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    CONFIG = build_chat_config(st.session_state["thread_id"])
    current_thread = str(st.session_state["thread_id"])
    if not st.session_state["thread_titles"].get(current_thread):
        title = generate_title(user_input, thread_id=current_thread)
        st.session_state["thread_titles"][current_thread] = title
        asyncio.run(save_thread_title(current_thread, title))

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    with st.chat_message("assistant"):
        tool_activity = st.container()
        tool_statuses = {}

        def response_stream():
            for event in chat_stream_sync(
                user_input,
                CONFIG["configurable"]["thread_id"],
                config=CONFIG,
            ):
                event_type = event["type"]
                tool_name = event.get("name", "tool")
                run_id = event.get("run_id", tool_name)

                if event_type == "tool_start":
                    with tool_activity:
                        tool_statuses[run_id] = st.status(
                            f"Using tool: {tool_name}",
                            expanded=True,
                        )
                elif event_type in ("tool_end", "tool_error"):
                    status = tool_statuses.pop(run_id, None)
                    if status is not None:
                        failed = event_type == "tool_error"
                        status.update(
                            label=(
                                f"Tool failed: {tool_name}"
                                if failed
                                else f"Used tool: {tool_name}"
                            ),
                            state="error" if failed else "complete",
                            expanded=False,
                        )
                elif event_type == "text":
                    yield event["text"]

        ai_message = st.write_stream(response_stream())
    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
