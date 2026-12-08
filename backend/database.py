import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

from backend.config import CHATBOT_DB_PATH, TITLE_DB_PATH

conn = sqlite3.connect(database=str(CHATBOT_DB_PATH), check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)


def _init_title_db() -> None:
    with sqlite3.connect(str(TITLE_DB_PATH)) as title_conn:
        title_conn.execute(
            "CREATE TABLE IF NOT EXISTS thread_titles (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
        )


def save_thread_title(thread_id: str, title: str) -> None:
    """Persist a thread's title in SQLite."""
    _init_title_db()
    with sqlite3.connect(str(TITLE_DB_PATH)) as title_conn:
        title_conn.execute(
            "INSERT OR REPLACE INTO thread_titles (thread_id, title) VALUES (?, ?)",
            (str(thread_id), title),
        )


def load_thread_titles() -> dict[str, str]:
    """Load all saved thread titles from SQLite."""
    _init_title_db()
    with sqlite3.connect(str(TITLE_DB_PATH)) as title_conn:
        rows = title_conn.execute("SELECT thread_id, title FROM thread_titles").fetchall()
    return dict(rows)


def retrieve_all_thread() -> set[str]:
    """Return all thread IDs stored in the LangGraph SQLite checkpointer."""
    all_threads: set[str] = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return all_threads
