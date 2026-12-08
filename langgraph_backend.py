from collections.abc import Iterator
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.0, max_tokens=4000)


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

    
checkpointer = MemorySaver()

graph = StateGraph(ChatbotState)
graph.add_node("chatNode", chatNode)
graph.add_edge(START, "chatNode")
graph.add_edge("chatNode", END)
chatbot = graph.compile(checkpointer=checkpointer)


def chat_stream(prompt: str, thread_id: str) -> Iterator[str]:
    """Yield assistant text chunks from one conversation's LangGraph thread."""
    if not prompt.strip():
        return

    for message_chunk, metadata in chatbot.stream(
        {"messages": [HumanMessage(content=prompt.strip())]},
        config={"configurable": {"thread_id": thread_id}},
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") == "chatNode" and isinstance(
            message_chunk.content, str
        ):
            if message_chunk.content:
                yield message_chunk.content


def generate_title(user_message: str) -> str:
    """Generate a title for a chat based on the user's first message."""
    prompt = f"Summarize this messafe in a 3-5 word chat tilte (no quotes): {user_message}"
    return llm.invoke(prompt, max_tokens=20).content.strip()

if __name__ == "__main__":
    prompt = input("Enter your message: ")
    for chunk in chat_stream(prompt, "cli"):
        print(chunk, end="", flush=True)
    print()