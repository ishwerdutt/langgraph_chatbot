import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun 

from backend.config import (
    BASE_DIR,
    TITLE_MAX_TOKENS,
    build_chat_config,
    build_title_config,
    llm,
)
from backend.database import checkpointer

# tools
# stock tool

@tool
def get_stock_price(symbol: str) -> str:
    """Get the latest available stock price for a given symbol."""

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return "Error: Alpha Vantage API key is missing."

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol.upper(),
        "apikey": api_key
    }

    url = "https://www.alphavantage.co/query?" + urlencode(params)

    try:
        with urlopen(url, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))

        quote = data.get("Global Quote", {})

        if not quote:
            message = (
                data.get("Note")
                or data.get("Information")
                or data.get("Error Message")
                or "No quote data available."
            )
            return f"Error: {message}"

        price = quote.get("05. price")

        if price is None:
            return f"Error: Price unavailable for {symbol}."

        return (
            f"The current stock price for {symbol.upper()} "
            f"is ${float(price):.2f}."
        )

    except HTTPError as e:
        return f"HTTP Error: {e.code}"

    except URLError as e:
        return f"Network Error: {e.reason}"

    except (ValueError, KeyError) as e:
        return f"Data parsing error: {e}"
    
# srach tool
@tool
def search_web(query: str) -> str:
    """Search the web using DuckDuckGo and return the top result."""
    try:
        search_results = DuckDuckGoSearchRun().run(query)
        return search_results or "No results found."
    except Exception as e:
        return f"Error during search: {str(e)}"    


UPLOADS_DIR = BASE_DIR / "uploads"


@tool
def upload_file(filename: str, content: str) -> str:
    """Save text content to a file in the uploads directory."""
    safe_name = Path(filename).name
    if not safe_name:
        return "Error: Invalid filename."
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOADS_DIR / safe_name
    target.write_text(content, encoding="utf-8")
    return f"Saved '{safe_name}' ({len(content)} chars)."


@tool
def read_file(filename: str) -> str:
    """Read and return the contents of a file from the uploads directory."""
    safe_name = Path(filename).name
    target = UPLOADS_DIR / safe_name
    if not target.is_file():
        return f"Error: File '{safe_name}' not found in uploads."
    return target.read_text(encoding="utf-8")


@tool
def list_files() -> str:
    """List all uploaded files in the uploads directory, newest first."""
    if not UPLOADS_DIR.exists():
        return "No files have been uploaded yet."
    files = sorted(
        (p for p in UPLOADS_DIR.iterdir() if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not files:
        return "No files have been uploaded yet."
    return "Uploaded files (newest first):\n" + "\n".join(f"- {f.name}" for f in files)


tools = [get_stock_price, search_web, upload_file, read_file, list_files]
# binding the llm to these tools
llm_with_tools = llm.bind_tools(tools)

class ChatbotState(TypedDict):
    # LangGraph merges each node's returned messages into this conversation.
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful assistant with access to tools. "
        "When the user asks about an uploaded document or file without giving its exact name, "
        "call `list_files` first to see the available files (newest first), then call `read_file`."
    )
)


def chatNode(state: ChatbotState) -> ChatbotState:
    response: AIMessageChunk | None = None
    messages = [SYSTEM_PROMPT, *state["messages"]]
    # Streaming inside the node lets chatbot.stream(..., stream_mode="messages")
    # forward model chunks directly to the Streamlit frontend.
    for chunk in llm_with_tools.stream(messages):
        response = chunk if response is None else response + chunk

    if response is None:
        raise RuntimeError("The language model returned no response.")

    # Preserve tool_calls on the assistant message so tools_condition can route to ToolNode.
    return {
        "messages": [
            AIMessage(
                content=response.content,
                tool_calls=response.tool_calls,
            )
        ]
    }

tools_node = ToolNode(tools=tools)

graph = StateGraph(ChatbotState)
graph.add_node("chatNode", chatNode)
graph.add_node("tools", tools_node)
graph.add_edge(START, "chatNode")
graph.add_conditional_edges("chatNode", tools_condition)
graph.add_edge("tools", "chatNode")
chatbot = graph.compile(checkpointer=checkpointer)


def _extract_text(content: object) -> str:
    """Extract plain text from either a string or Responses API content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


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
            message_chunk, AIMessageChunk
        ):
            text = _extract_text(message_chunk.content)
            if text:
                yield text


def generate_title(user_message: str, thread_id: str | None = None) -> str:
    """Create a short sidebar title from the first few words of the user's message."""
    words = user_message.strip().split()
    if not words:
        return "New Chat"
    title = " ".join(words[:5])
    return title[:40].rstrip() + ("..." if len(title) > 40 or len(words) > 5 else "")


if __name__ == "__main__":
    prompt = input("Enter your message: ")
    for chunk in chat_stream(prompt, "cli"):
        print(chunk, end="", flush=True)
    print()
