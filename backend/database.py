import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from backend.config import CHATBOT_DB_PATH, TITLE_DB_PATH

async_checkpointer_factory = AsyncSqliteSaver.from_conn_string


async def save_thread_title(thread_id: str, title: str) -> None:
    """Persist a thread's title in SQLite."""
    async with aiosqlite.connect(str(TITLE_DB_PATH)) as title_conn:
        await title_conn.execute(
            "CREATE TABLE IF NOT EXISTS thread_titles "
            "(thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
        )
        await title_conn.execute(
            "INSERT OR REPLACE INTO thread_titles (thread_id, title) VALUES (?, ?)",
            (str(thread_id), title),
        )
        await title_conn.commit()


async def load_thread_titles() -> dict[str, str]:
    """Load all saved thread titles from SQLite."""
    async with aiosqlite.connect(str(TITLE_DB_PATH)) as title_conn:
        await title_conn.execute(
            "CREATE TABLE IF NOT EXISTS thread_titles "
            "(thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
        )
        await title_conn.commit()
        async with title_conn.execute(
            "SELECT thread_id, title FROM thread_titles"
        ) as cursor:
            rows = await cursor.fetchall()
    return dict(rows)


async def retrieve_all_thread() -> set[str]:
    """Return all thread IDs stored in the LangGraph SQLite checkpointer."""
    all_threads: set[str] = set()
    async with async_checkpointer_factory(str(CHATBOT_DB_PATH)) as saver:
        async for checkpoint in saver.alist(None):
            all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return all_threads
