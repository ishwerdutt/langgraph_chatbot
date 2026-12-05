import uuid
from typing import Any

import streamlit as st

from langgraph_backend import chat_stream


# Configure the browser tab and keep the chat in a focused centered layout.
st.set_page_config(
    page_title="LangGraph Chat",
    page_icon=":material/forum:",
    layout="centered",
)

Message = dict[str, Any]


def new_id() -> str:
    return uuid.uuid4().hex


def conversations() -> dict[str, list[Message]]:
    # Keep conversations separate for each browser session.
    return st.session_state.setdefault("conversations", {})


def open_conversation_id() -> str:
    # The open thread ID is also used as LangGraph's memory thread ID.
    return st.session_state.setdefault("open_conversation_id", new_id())


def messages() -> list[Message]:
    return conversations().setdefault(open_conversation_id(), [])


def new_chat() -> None:
    # Switch to a fresh conversation without deleting any existing chats.
    if messages():
        st.session_state.open_conversation_id = new_id()


def open_chat(conversation_id: str) -> None:
    st.session_state.open_conversation_id = conversation_id


def retry_last_message() -> None:
    st.session_state.retry_pending = True


def chat_title(history: list[Message]) -> str:
    # Use the first user prompt as a readable sidebar conversation title.
    first_user_message = next(
        (message["content"] for message in history if message["role"] == "user"),
        "New conversation",
    )
    title = str(first_user_message).strip().replace("\n", " ")
    return title[:48] + ("..." if len(title) > 48 else "")


def transcript(history: list[Message]) -> str:
    # Build a Markdown export containing both sides of the conversation.
    return "\n\n".join(
        f"**You:** {message['content']}"
        if message["role"] == "user"
        else f"**Assistant:** {message['content']}"
        for message in history
    )


with st.sidebar:
    # Sidebar controls manage multiple conversations and recent chat history.
    st.title("LangGraph")
    st.button(
        "New chat",
        icon=":material/edit_square:",
        width="stretch",
        on_click=new_chat,
    )

    recent = [
        (conversation_id, history)
        for conversation_id, history in reversed(conversations().items())
        if history
    ]
    if recent:
        st.caption("Recent")
        with st.container(gap=None):
            for conversation_id, history in recent:
                label = chat_title(history)
                st.button(
                    f"**{label}**"
                    if conversation_id == open_conversation_id()
                    else label,
                    type="tertiary",
                    wrap=False,
                    key=f"chat_{conversation_id}",
                    on_click=open_chat,
                    args=(conversation_id,),
                )

history = messages()

if history:
    # Completed conversations show a title and a downloadable transcript.
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.markdown(f"**{chat_title(history)}**", width="content")
        st.download_button(
            "",
            transcript(history),
            file_name="langgraph-chat.md",
            mime="text/markdown",
            icon=":material/download:",
            type="tertiary",
            on_click="ignore",
            help="Download the conversation",
        )
else:
    # Start-screen copy and suggestion chips are shown before the first prompt.
    st.title("How can I help?", anchor=False)
    st.markdown(":gray[Ask a question to start a conversation.]")

for message in history:
    # Render stored messages so switching chats restores the full conversation.
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

retrying = bool(st.session_state.pop("retry_pending", False))
if history and history[-1]["role"] == "user" and not retrying:
    with st.chat_message("assistant"):
        st.caption("The last response did not complete.")
        st.button(
            "Retry",
            icon=":material/refresh:",
            type="tertiary",
            on_click=retry_last_message,
        )

suggestions = {
    "Explain a topic": "Explain a concept in simple terms",
    "Help me brainstorm": "Help me brainstorm ideas",
    "Review my code": "Review code and suggest improvements",
}

prompt: str | None = st.chat_input(
    "Message LangGraph",
    submit_mode="disable",
)

if retrying and history and history[-1]["role"] == "user":
    prompt = history[-1]["content"]

if prompt is None and not history:
    picked = st.pills(
        "Try asking",
        list(suggestions),
        label_visibility="collapsed",
        key=f"suggestions_{open_conversation_id()}",
    )
    if picked:
        prompt = suggestions[picked]

if prompt:
    prompt = prompt.strip()
    if prompt:
        # Move the active chat to the end so it appears first in Recent.
        conversations()[open_conversation_id()] = conversations().pop(
            open_conversation_id()
        )
        if not retrying:
            history.append(
                {
                    "id": new_id(),
                    "role": "user",
                    "content": prompt,
                }
            )
            with st.chat_message("user"):
                st.markdown(prompt)

        with st.chat_message("assistant"):
            # Stream tokens as they arrive; retain the final text in history.
            answer = st.write_stream(
                chat_stream(prompt, open_conversation_id()),
                cursor=":primary[▍]",
            )
        history.append(
            {
                "id": new_id(),
                "role": "assistant",
                "content": answer,
            }
        )
