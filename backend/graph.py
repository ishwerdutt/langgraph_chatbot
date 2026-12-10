import asyncio
import os
import queue
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.state import CompiledStateGraph

from backend.config import (
    BASE_DIR,
    build_chat_config,
    llm,
)
from backend.database import CHATBOT_DB_PATH, async_checkpointer_factory

MCP_SERVER_CONFIG = {
    "chatbot-tools": {
        "transport": "stdio",
        "command": os.fspath(sys.executable),
        "args": ["-m", "backend.mcp_server"],
        "cwd": os.fspath(BASE_DIR),
    }
}
MCP_CLIENT = MultiServerMCPClient(MCP_SERVER_CONFIG)
UPLOADS_DIR = BASE_DIR / "uploads"
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_LOOP_LOCK = threading.Lock()


class ChatbotState(TypedDict):
    # LangGraph merges each node's returned messages into this conversation.
    messages: Annotated[list[BaseMessage], add_messages]


class ChatStreamEvent(TypedDict, total=False):
    type: Literal["text", "tool_start", "tool_end", "tool_error"]
    text: str
    name: str
    run_id: str


SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful assistant with access to tools. "
        "When the user asks about an uploaded document or file without giving its exact name, "
        "call `list_files` first to see the available files (newest first), then call `read_file`."
    )
)


def build_graph(
    tools: list[BaseTool], checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """Build the chatbot graph with tools discovered from the MCP server."""
    llm_with_tools = llm.bind_tools(tools)

    async def chat_node(state: ChatbotState) -> ChatbotState:
        response: AIMessageChunk | None = None
        messages = [SYSTEM_PROMPT, *state["messages"]]
        async for chunk in llm_with_tools.astream(messages):
            response = chunk if response is None else response + chunk

        if response is None:
            raise RuntimeError("The language model returned no response.")

        return {
            "messages": [
                AIMessage(
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            ]
        }

    graph_builder = StateGraph(ChatbotState)
    graph_builder.add_node("chatNode", chat_node)
    graph_builder.add_node("tools", ToolNode(tools=tools))
    graph_builder.add_edge(START, "chatNode")
    graph_builder.add_conditional_edges("chatNode", tools_condition)
    graph_builder.add_edge("tools", "chatNode")
    return graph_builder.compile(checkpointer=checkpointer)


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


async def chat_stream(
    prompt: str, thread_id: str, config: dict | None = None
) -> AsyncIterator[ChatStreamEvent]:
    """Yield assistant text and tool activity from one LangGraph conversation."""
    if not prompt.strip():
        return

    stream_config = build_chat_config(thread_id)
    if config:
        stream_config.update(config)

    tools = await MCP_CLIENT.get_tools()
    async with async_checkpointer_factory(str(CHATBOT_DB_PATH)) as saver:
        chatbot = build_graph(tools, checkpointer=saver)
        async for event in chatbot.astream_events(
            {"messages": [HumanMessage(content=prompt.strip())]},
            config=stream_config,
            version="v2",
        ):
            event_type = event.get("event")
            run_id = event.get("run_id")
            name = event.get("name")
            if event_type == "on_tool_start":
                yield {
                    "type": "tool_start",
                    "name": name or "tool",
                    "run_id": run_id or "",
                }
            elif event_type == "on_tool_end":
                yield {
                    "type": "tool_end",
                    "name": name or "tool",
                    "run_id": run_id or "",
                }
            elif event_type == "on_tool_error":
                yield {
                    "type": "tool_error",
                    "name": name or "tool",
                    "run_id": run_id or "",
                }
            elif event_type == "on_chat_model_stream":
                metadata = event.get("metadata", {})
                chunk = event.get("data", {}).get("chunk")
                if metadata.get("langgraph_node") == "chatNode" and isinstance(
                    chunk, AIMessageChunk
                ):
                    text = _extract_text(chunk.content)
                    if text:
                        yield {"type": "text", "text": text}


def _get_async_loop() -> asyncio.AbstractEventLoop:
    global _ASYNC_LOOP
    with _ASYNC_LOOP_LOCK:
        if _ASYNC_LOOP is None:
            _ASYNC_LOOP = asyncio.new_event_loop()
            loop = _ASYNC_LOOP

            def run_loop() -> None:
                asyncio.set_event_loop(loop)
                loop.run_forever()

            threading.Thread(
                target=run_loop,
                name="chatbot-async-loop",
                daemon=True,
            ).start()
        return _ASYNC_LOOP


def chat_stream_sync(
    prompt: str, thread_id: str, config: dict | None = None
) -> Iterator[ChatStreamEvent]:
    """Bridge the async chat stream to Streamlit without closing its event loop."""
    events: queue.Queue[ChatStreamEvent | Exception | None] = queue.Queue()

    async def produce_events() -> None:
        try:
            async for event in chat_stream(prompt, thread_id, config):
                events.put(event)
        except Exception as error:
            events.put(error)
        else:
            events.put(None)

    future = asyncio.run_coroutine_threadsafe(produce_events(), _get_async_loop())
    try:
        while True:
            event = events.get()
            if event is None:
                future.result()
                return
            if isinstance(event, Exception):
                raise event
            yield event
    finally:
        if not future.done():
            future.cancel()


async def load_conversation(thread_id: str) -> list[BaseMessage]:
    """Load one conversation from its LangGraph thread."""
    tools = await MCP_CLIENT.get_tools()
    async with async_checkpointer_factory(str(CHATBOT_DB_PATH)) as saver:
        chatbot = build_graph(tools, checkpointer=saver)
        state = await chatbot.aget_state(
            config={"configurable": {"thread_id": thread_id}}
        )
        return state.values.get("messages", [])


def generate_title(user_message: str, thread_id: str | None = None) -> str:
    """Create a short sidebar title from the first few words of the user's message."""
    words = user_message.strip().split()
    if not words:
        return "New Chat"
    title = " ".join(words[:5])
    return title[:40].rstrip() + ("..." if len(title) > 40 or len(words) > 5 else "")


async def _main() -> None:
    prompt = input("Enter your message: ")
    async for event in chat_stream(prompt, "cli"):
        if event["type"] == "tool_start":
            print(f"\nUsing tool: {event['name']}")
        elif event["type"] == "text":
            print(event["text"], end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(_main())
