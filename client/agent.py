"""
agent.py — LangChain / LangGraph agent that connects to all three MCP servers
           (math, text, data) simultaneously and runs queries with full tracking.

Architecture
────────────
  MultiServerMCPClient  →  spawns three FastMCP server sub-processes (stdio)
  ChatOpenAI            →  the reasoning model (GPT-4o-mini by default)
  create_react_agent    →  LangGraph ReAct loop
  MCPTracker            →  Rich console + JSONL logging for every step
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from rich.console import Console
from rich.panel import Panel

# ── path wiring so imports work regardless of working directory ──────────────
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.tracker import MCPTracker  # noqa: E402 (must be after sys.path fix)

load_dotenv()

console = Console()

SERVERS_DIR = PROJECT_ROOT / "servers"
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)


# ─── Server configuration ──────────────────────────────────────────────────────


def _server_config() -> Dict[str, Any]:
    """Return the MultiServerMCPClient config for all three servers."""
    # Pass FASTMCP_LOG_LEVEL=ERROR to each sub-process so the FastMCP banner
    # and INFO logs don't bleed into the console while the tracker is running.
    silent_env = {**os.environ, "FASTMCP_LOG_LEVEL": "ERROR"}
    return {
        "math_server": {
            "command": sys.executable,  # same Python interpreter
            "args": [str(SERVERS_DIR / "math_server.py")],
            "transport": "stdio",
            "env": silent_env,
        },
        "text_server": {
            "command": sys.executable,
            "args": [str(SERVERS_DIR / "text_server.py")],
            "transport": "stdio",
            "env": silent_env,
        },
        "data_server": {
            "command": sys.executable,
            "args": [str(SERVERS_DIR / "data_server.py")],
            "transport": "stdio",
            "env": silent_env,
        },
    }


# ─── Public entry point ────────────────────────────────────────────────────────


async def run_query(query: str) -> str:
    """
    Run `query` through the multi-server MCP agent.

    1. Spawns the three MCP server sub-processes.
    2. Collects all tools they expose.
    3. Invokes the ReAct agent with live Rich tracking.
    4. Returns the final answer string.
    """
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    log_file = str(LOGS_DIR / f"run_{int(time.time())}.jsonl")

    tracker = MCPTracker(log_file=log_file)

    # ── print the user query ─────────────────────────────────────────────────
    console.print(
        Panel(
            f"[bold yellow]{query}[/bold yellow]",
            title="[bold yellow]💬  USER QUERY[/bold yellow]",
            border_style="yellow",
        )
    )

    # langchain-mcp-adapters 0.1.0+: no async context manager; call get_tools() directly.
    client = MultiServerMCPClient(_server_config())
    tools = await client.get_tools()

    server_names = list(_server_config().keys())
    tool_names = [t.name for t in tools]
    console.print(
        f"[dim]Connected to {len(server_names)} servers "
        f"({', '.join(server_names)}) "
        f"with {len(tools)} tools: {', '.join(tool_names)}[/dim]\n"
    )

    model = ChatOpenAI(model=model_name, temperature=0)
    agent = create_react_agent(model, tools)

    config: Dict[str, Any] = {"callbacks": [tracker]}
    result = await agent.ainvoke({"messages": [("human", query)]}, config=config)

    # ── final answer ─────────────────────────────────────────────────────────
    final_answer: str = ""
    if result.get("messages"):
        final_answer = str(result["messages"][-1].content)

    console.print(
        Panel(
            final_answer or "[dim](no output)[/dim]",
            title="[bold green]✅  FINAL ANSWER[/bold green]",
            border_style="green",
        )
    )

    tracker.print_summary()
    console.print(f"[dim]📝 Full log → {log_file}[/dim]\n")

    return final_answer
