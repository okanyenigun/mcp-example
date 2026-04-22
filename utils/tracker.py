"""
tracker.py — LangChain callback handler that logs every MCP interaction to the
             Rich console and optionally to a JSONL file.

What gets tracked
─────────────────
  • Agent start / end
  • Every LLM call  (model name, message count, latency)
  • Every tool call (tool name, owning server, arguments, latency)
  • Tool results and errors
  • Per-run summary (LLM calls, tool calls, total wall-clock time)
"""

import json
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# Map each tool name to the server that owns it.
# Mirrors the tool registrations in the three server files.
TOOL_SERVER_MAP: Dict[str, str] = {
    # Math Server
    "add": "math_server",
    "subtract": "math_server",
    "multiply": "math_server",
    "divide": "math_server",
    "power": "math_server",
    "square_root": "math_server",
    "calculate_percentage": "math_server",
    # Text Server
    "count_words": "text_server",
    "word_frequency": "text_server",
    "reverse_text": "text_server",
    "transform_case": "text_server",
    "find_and_replace": "text_server",
    "extract_emails": "text_server",
    "count_vowels_consonants": "text_server",
    # Data Server
    "generate_numbers": "data_server",
    "calculate_statistics": "data_server",
    "find_outliers": "data_server",
    "sort_values": "data_server",
    "normalize_values": "data_server",
}

SERVER_COLORS: Dict[str, str] = {
    "math_server": "cyan",
    "text_server": "green",
    "data_server": "yellow",
    "unknown": "white",
}


class MCPTracker(BaseCallbackHandler):
    """
    Rich-formatted, JSONL-backed callback handler.

    Attach as a LangChain callback to see every step of an MCP-powered
    agent run in real time.
    """

    def __init__(self, log_file: Optional[str] = None) -> None:
        super().__init__()
        self.log_file = log_file

        # Counters reset after each top-level run.
        self.llm_call_count: int = 0
        self.tool_call_count: int = 0
        self.start_time: Optional[float] = None
        self._is_started: bool = False

        # Per-step timing stamps
        self._llm_start: Optional[float] = None
        self._tool_start: Optional[float] = None

        # Accumulated log entries for the current run
        self.log_entries: List[Dict[str, Any]] = []

    # ──────────────────────────────────────────────────────────── helpers ──────

    def _elapsed(self, since: Optional[float]) -> str:
        if since is None:
            return "?s"
        return f"{time.time() - since:.2f}s"

    def _write_log(self, event: str, data: Dict[str, Any]) -> None:
        entry: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "event": event,
            "data": data,
        }
        self.log_entries.append(entry)
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")

    def _reset(self) -> None:
        self.llm_call_count = 0
        self.tool_call_count = 0
        self.start_time = None
        self._is_started = False
        self.log_entries = []

    # ──────────────────────────────────────────── chain / agent lifecycle ──────

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """Fire once for the outermost chain (the agent graph)."""
        if not self._is_started:
            self._is_started = True
            self.start_time = time.time()
            run_id = str(kwargs.get("run_id", ""))
            name = serialized.get("name", serialized.get("id", ["?"])[-1])
            console.print(
                Panel(
                    f"[bold]Runnable:[/bold] {name}\n[dim]Run ID : {run_id}[/dim]",
                    title="[bold green]▶  AGENT STARTED[/bold green]",
                    border_style="green",
                    expand=False,
                )
            )
            self._write_log("agent_start", {"runnable": name, "run_id": run_id})

    # ────────────────────────────────────────────────────── LLM callbacks ──────

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[Any]],
        **kwargs: Any,
    ) -> None:
        self.llm_call_count += 1
        self._llm_start = time.time()

        model_name = serialized.get("kwargs", {}).get("model_name", "unknown-model")
        flat = [msg for batch in messages for msg in batch]

        tbl = Table(box=box.SIMPLE, show_header=True, header_style="bold dim")
        tbl.add_column("Role", style="cyan", width=14)
        tbl.add_column("Content preview", style="white")
        for msg in flat:
            role = type(msg).__name__.replace("Message", "")
            preview = str(msg.content)[:120].replace("\n", " ")
            if len(str(msg.content)) > 120:
                preview += "…"
            tbl.add_row(role, preview)

        console.print(
            Panel(
                tbl,
                title=(
                    f"[bold blue]🤖  LLM CALL  #{self.llm_call_count}[/bold blue]"
                    f"  [dim]model={model_name}   messages={len(flat)}[/dim]"
                ),
                border_style="blue",
                expand=False,
            )
        )
        self._write_log(
            "llm_call",
            {
                "call_number": self.llm_call_count,
                "model": model_name,
                "messages": len(flat),
            },
        )

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        elapsed = self._elapsed(self._llm_start)
        tool_names: List[str] = []

        # Inspect the first generation batch for tool-call decisions
        if response.generations:
            for gen in response.generations[0]:
                msg = getattr(gen, "message", None)
                if msg is None:
                    continue
                # New-style tool_calls attribute (LangChain 0.3+)
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    tool_names.extend(tc.get("name", "?") for tc in msg.tool_calls)
                # Fallback: additional_kwargs["tool_calls"]
                elif hasattr(msg, "additional_kwargs"):
                    for tc in msg.additional_kwargs.get("tool_calls", []):
                        tool_names.append(tc.get("function", {}).get("name", "?"))

        extra = ""
        if tool_names:
            extra = f"  [yellow]→ will call: {', '.join(tool_names)}[/yellow]"
        console.print(f"  [blue]LLM responded[/blue]  [dim]⏱ {elapsed}[/dim]{extra}")
        self._write_log(
            "llm_end", {"elapsed": elapsed, "tool_calls_requested": tool_names}
        )

    # ───────────────────────────────────────────────────── Tool callbacks ──────

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        self.tool_call_count += 1
        self._tool_start = time.time()

        tool_name = serialized.get("name", "unknown")
        server = TOOL_SERVER_MAP.get(tool_name, "unknown")
        color = SERVER_COLORS.get(server, "white")

        try:
            parsed = json.loads(input_str)
            args_display = json.dumps(parsed, indent=2)
        except (json.JSONDecodeError, TypeError):
            args_display = str(input_str)

        console.print(
            Panel(
                f"[bold]Tool  :[/bold]  [{color}]{tool_name}[/{color}]\n"
                f"[bold]Server:[/bold]  [{color}]{server}[/{color}]\n"
                f"[bold]Args  :[/bold]\n{args_display}",
                title=f"[bold {color}]🔧  TOOL CALL  #{self.tool_call_count}[/bold {color}]",
                border_style=color,
                expand=False,
            )
        )
        self._write_log(
            "tool_start",
            {
                "call_number": self.tool_call_count,
                "tool": tool_name,
                "server": server,
                "args": args_display,
            },
        )

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        elapsed = self._elapsed(self._tool_start)
        preview = str(output)[:400]
        if len(str(output)) > 400:
            preview += "\n[dim]… (truncated)[/dim]"

        console.print(
            Panel(
                preview,
                title=f"[bold green]✓  TOOL RESULT[/bold green]  [dim]⏱ {elapsed}[/dim]",
                border_style="green",
                expand=False,
            )
        )
        self._write_log(
            "tool_end", {"elapsed": elapsed, "output_preview": str(output)[:600]}
        )

    def on_tool_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        **kwargs: Any,
    ) -> None:
        console.print(
            Panel(
                f"[red]{error}[/red]",
                title="[bold red]✗  TOOL ERROR[/bold red]",
                border_style="red",
                expand=False,
            )
        )
        self._write_log("tool_error", {"error": str(error)})

    # ─────────────────────────────────────────────────── Summary (manual) ──────

    def print_summary(self) -> None:
        """
        Call this manually after agent.ainvoke() returns to print
        the run summary table.  Resets all counters afterwards.
        """
        total = self._elapsed(self.start_time)

        tbl = Table(box=box.ROUNDED, show_header=False, padding=(0, 1))
        tbl.add_column("Metric", style="bold", width=18)
        tbl.add_column("Value", style="cyan")
        tbl.add_row("LLM Calls", str(self.llm_call_count))
        tbl.add_row("Tool Calls", str(self.tool_call_count))
        tbl.add_row("Total Time", total)
        if self.log_file:
            tbl.add_row("Log File", self.log_file)

        console.print(
            Panel(
                tbl,
                title="[bold yellow]📊  RUN SUMMARY[/bold yellow]",
                border_style="yellow",
            )
        )
        self._write_log(
            "run_summary",
            {
                "llm_calls": self.llm_call_count,
                "tool_calls": self.tool_call_count,
                "total_elapsed": total,
            },
        )
        self._reset()
