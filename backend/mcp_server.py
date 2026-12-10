import asyncio
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from ddgs import DDGS
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("chatbot-tools")
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"


@mcp.tool
async def get_stock_price(symbol: str) -> str:
    """Get the latest available stock price for a given symbol."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return "Error: Alpha Vantage API key is missing."

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol.upper(),
        "apikey": api_key,
    }
    url = "https://www.alphavantage.co/query?" + urlencode(params)

    try:
        def fetch_quote() -> dict[str, Any]:
            with urlopen(url, timeout=15) as response:
                return json.loads(response.read().decode("utf-8"))

        data = await asyncio.to_thread(fetch_quote)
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

        return f"The current stock price for {symbol.upper()} is ${float(price):.2f}."
    except HTTPError as error:
        return f"HTTP Error: {error.code}"
    except URLError as error:
        return f"Network Error: {error.reason}"
    except (ValueError, KeyError) as error:
        return f"Data parsing error: {error}"


@mcp.tool
async def search_web(query: str) -> str:
    """Search the web using DuckDuckGo and return the top results."""
    results = await asyncio.to_thread(lambda: DDGS().text(query, max_results=1))
    if not results:
        return "No results found."
    result = results[0]
    return (
        f"{result.get('title', '')}: {result.get('body', '')} "
        f"({result.get('href', '')})"
    )


@mcp.tool
async def upload_file(filename: str, content: str) -> str:
    """Save text content to a file in the uploads directory."""
    safe_name = Path(filename).name
    if not safe_name:
        return "Error: Invalid filename."

    def save() -> None:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        (UPLOADS_DIR / safe_name).write_text(content, encoding="utf-8")

    await asyncio.to_thread(save)
    return f"Saved '{safe_name}' ({len(content)} chars)."


@mcp.tool
async def read_file(filename: str) -> str:
    """Read and return the contents of a file from the uploads directory."""
    safe_name = Path(filename).name

    def read() -> str:
        target = UPLOADS_DIR / safe_name
        if not target.is_file():
            return f"Error: File '{safe_name}' not found in uploads."
        return target.read_text(encoding="utf-8")

    return await asyncio.to_thread(read)


@mcp.tool
async def list_files() -> str:
    """List all uploaded files in the uploads directory, newest first."""

    def list_uploaded() -> str:
        if not UPLOADS_DIR.exists():
            return "No files have been uploaded yet."
        files = sorted(
            (path for path in UPLOADS_DIR.iterdir() if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not files:
            return "No files have been uploaded yet."
        return "Uploaded files (newest first):\n" + "\n".join(
            f"- {path.name}" for path in files
        )

    return await asyncio.to_thread(list_uploaded)


if __name__ == "__main__":
    mcp.run(transport="stdio")
