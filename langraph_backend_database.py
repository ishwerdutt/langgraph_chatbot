import sqlite3
from collections.abc import Iterator
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import sqlite3
load_dotenv()

llm = ChatOpenAI(model_name="gpt-6-luna", max_tokens=4000)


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

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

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

    stream_config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": str(thread_id)},
        "run_name": "chat_turn",
    }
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
    invoke_config = (
        {"metadata": {"thread_id": str(thread_id)}, "run_name": "generate_title"}
        if thread_id is not None
        else None
    )
    return llm.invoke(prompt, max_tokens=20, config=invoke_config).content.strip()


_TITLE_DB_PATH = "chat_titles.db"


def _init_title_db() -> None:
    with sqlite3.connect(_TITLE_DB_PATH) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS thread_titles (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
        )


def save_thread_title(thread_id: str, title: str) -> None:
    """Persist a thread's title in SQLite."""
    _init_title_db()
    with sqlite3.connect(_TITLE_DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO thread_titles (thread_id, title) VALUES (?, ?)",
            (str(thread_id), title),
        )


def load_thread_titles() -> dict[str, str]:
    """Load all saved thread titles from SQLite."""
    _init_title_db()
    with sqlite3.connect(_TITLE_DB_PATH) as conn:
        rows = conn.execute("SELECT thread_id, title FROM thread_titles").fetchall()
    return dict(rows)


def retrieve_all_thread():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return all_threads

if __name__ == "__main__":
    prompt = input("Enter your message: ")
    for chunk in chat_stream(prompt, "cli"):
        print(chunk, end="", flush=True)
    print()
    