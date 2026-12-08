import json
import os
from collections.abc import Iterator
from typing import Annotated, TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun 

from backend.config import (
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


tools = [get_stock_price, search_web]
# binding the llm to these tools
llm_with_tools = llm.bind_tools(tools)

class ChatbotState(TypedDict):
    # LangGraph merges each node's returned messages into this conversation.
    messages: Annotated[list[BaseMessage], add_messages]


def chatNode(state: ChatbotState) -> ChatbotState:
    response: AIMessageChunk | None = None
    # Streaming inside the node lets chatbot.stream(..., stream_mode="messages")
    # forward model chunks directly to the Streamlit frontend.
    for chunk in llm_with_tools.stream(state["messages"]):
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
    """Generate a title for a chat based on the user's first message."""
    prompt = f"Summarize this messafe in a 3-5 word chat tilte (no quotes): {user_message}"
    invoke_config = build_title_config(thread_id) if thread_id is not None else None
    return llm.invoke(prompt, max_tokens=TITLE_MAX_TOKENS, config=invoke_config).content.strip()


if __name__ == "__main__":
    prompt = input("Enter your message: ")
    for chunk in chat_stream(prompt, "cli"):
        print(chunk, end="", flush=True)
    print()
