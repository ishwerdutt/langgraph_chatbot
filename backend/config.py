from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CHATBOT_DB_PATH = BASE_DIR / "chatbot.db"
TITLE_DB_PATH = BASE_DIR / "chat_titles.db"

LLM_MODEL = "gpt-6-luna"

LLM_MAX_TOKENS = 4000
TITLE_MAX_TOKENS = 500

CHAT_RUN_NAME = "chat_turn"
TITLE_RUN_NAME = "generate_title"

llm = ChatOpenAI(
    model_name=LLM_MODEL,
    max_tokens=LLM_MAX_TOKENS,
)


def build_chat_config(thread_id: str | object) -> dict:
    """Build LangGraph/LangSmith run config for a conversation thread."""
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": str(thread_id)},
        "run_name": CHAT_RUN_NAME,
    }


def build_title_config(thread_id: str | object) -> dict:
    """Build LangSmith run config for title generation."""
    return {
        "metadata": {"thread_id": str(thread_id)},
        "run_name": TITLE_RUN_NAME,
    }
