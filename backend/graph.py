from collections.abc import Iterator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from backend.config import (
    TITLE_MAX_TOKENS,
    build_chat_config,
    build_title_config,
    llm,
)
from backend.database import checkpointer


class ChatbotState(TypedDict):
    # LangGraph merges each node's returned messages into this conversation.
    messages: Annotated[list[BaseMessage], add_messages]


def chatNode(state: ChatbotState) -> ChatbotState:
    response: AIMessageChunk | None = None
    # Streaming inside the node lets chatbot.stream(..., stream_mode="messages")
    # forward model chunks directly to the Streamlit frontend.
    for chunk in llm.stream(state["messages"]):
        response = chunk if response is None else response + chunk

    if response is None:
        raise RuntimeError("The language model returned no response.")

    # Store the completed assistant turn while tokens stream to the frontend.
    return {"messages": [AIMessage(content=response.content)]}


graph = StateGraph(ChatbotState)
graph.add_node("chatNode", chatNode)
graph.add_edge(START, "chatNode")
graph.add_edge("chatNode", END)
chatbot = graph.compile(checkpointer=checkpointer)


def chat_stream(
    prompt: str, thread_id: str, config: dict | None = None
) -> Iterator[str]:
    """Yield assistant text chunks from one conversation's LangGraph thread."""
    if not prompt.strip():
        return

    stream_config = build_chat_config(thread_id)
    if config:
        stream_config.update(config)

    for message_chunk, metadata in chatbot.stream(
        {"messages": [HumanMessage(content=prompt.strip())]},
        config=stream_config,
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") == "chatNode" and isinstance(
            message_chunk.content, str
        ):
            if message_chunk.content:
                yield message_chunk.content


def generate_title(user_message: str, thread_id: str | None = None) -> str:
    """Generate a title for a chat based on the user's first message."""
    prompt = f"Summarize this messafe in a 3-5 word chat tilte (no quotes): {user_message}"
    invoke_config = build_title_config(thread_id) if thread_id is not None else None
    return llm.invoke(prompt, max_tokens=TITLE_MAX_TOKENS, config=invoke_config).content.strip()


if __name__ == "__main__":
    prompt = input("Enter your message: ")
    for chunk in chat_stream(prompt, "cli"):
        print(chunk, end="", flush=True)
    print()
