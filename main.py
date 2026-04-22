"""
main.py — Interactive entry point for the multi-server MCP demo.

Usage
─────
  python main.py                   # interactive menu
  python main.py --all             # run all demo queries
  python main.py --query "..."     # run a single custom query
"""

import argparse
import asyncio
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()

console = Console()

# ─── Demo queries ──────────────────────────────────────────────────────────────

DEMO_QUERIES = [
    # 1 — Math server
    "What is (15 + 27) × 3?  Also, what percentage is 42 of 200?  "
    "And what is the square root of 144?",
    # 2 — Text server
    "Count the words and sentences in:  'The quick brown fox jumps over the lazy dog.  "
    "Pack my box with five dozen liquor jugs.'  "
    "Then find the top-3 most frequent words.",
    # 3 — Data server
    "Generate 12 random numbers between 10 and 90 (seed=7), "
    "calculate their statistics, and flag any outliers.",
    # 4 — Cross-server: uses both Math and Data servers
    "Generate 10 numbers between 1 and 50 (seed=99), "
    "find the mean manually using add and divide tools, "
    "then verify with the calculate_statistics tool.",
]


# ─── Header ────────────────────────────────────────────────────────────────────


def _print_header() -> None:
    lines = [
        "[bold cyan]Multi-Server MCP Demo[/bold cyan]",
        "",
        "[dim]Three FastMCP servers, each exposing tools + resources + prompts:[/dim]",
        "  [cyan]●[/cyan]  [bold]Math Server[/bold]   — add, subtract, multiply, divide, power, sqrt, percentage",
        "  [green]●[/green]  [bold]Text Server[/bold]   — count_words, word_frequency, reverse, transform, extract_emails",
        "  [yellow]●[/yellow]  [bold]Data Server[/bold]   — generate_numbers, calculate_statistics, find_outliers, normalise",
        "",
        "[dim]Stack : FastMCP · LangChain · LangGraph · OpenAI · Rich[/dim]",
        "[dim]Track : live Rich panels + JSONL log files under logs/[/dim]",
    ]
    console.print(
        Panel(
            "\n".join(lines), title="[bold]🔌  MCP Example[/bold]", border_style="white"
        )
    )


# ─── Menu ──────────────────────────────────────────────────────────────────────


def _print_menu() -> None:
    console.print("\n[bold]Choose a query to run:[/bold]")
    for i, q in enumerate(DEMO_QUERIES, 1):
        preview = q[:90] + ("…" if len(q) > 90 else "")
        console.print(f"  [bold cyan]{i}.[/bold cyan]  {preview}")
    console.print(
        f"  [bold cyan]{len(DEMO_QUERIES) + 1}.[/bold cyan]  [dim]Run all demo queries[/dim]"
    )
    console.print(
        f"  [bold cyan]{len(DEMO_QUERIES) + 2}.[/bold cyan]  [dim]Enter a custom query[/dim]"
    )


# ─── Main ──────────────────────────────────────────────────────────────────────


async def _run(queries: list) -> None:
    from client.agent import run_query  # late import keeps startup fast

    for i, q in enumerate(queries):
        if len(queries) > 1:
            console.rule(f"[dim]Query {i + 1} / {len(queries)}[/dim]")
        await run_query(q)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-server MCP demo")
    parser.add_argument("--all", action="store_true", help="Run all demo queries")
    parser.add_argument(
        "--query", type=str, default="", help="Run a single custom query"
    )
    args = parser.parse_args()

    _print_header()

    if args.query:
        queries = [args.query]
    elif args.all:
        queries = DEMO_QUERIES
    else:
        _print_menu()
        all_idx = len(DEMO_QUERIES) + 1
        custom_idx = len(DEMO_QUERIES) + 2
        raw = input(f"\nEnter choice (1–{custom_idx}): ").strip()

        try:
            choice = int(raw)
        except ValueError:
            console.print("[yellow]Invalid input — running demo query 1.[/yellow]")
            choice = 1

        if 1 <= choice <= len(DEMO_QUERIES):
            queries = [DEMO_QUERIES[choice - 1]]
        elif choice == all_idx:
            queries = DEMO_QUERIES
        elif choice == custom_idx:
            custom = input("Enter your query: ").strip()
            queries = [custom] if custom else [DEMO_QUERIES[0]]
        else:
            console.print("[yellow]Out of range — running demo query 1.[/yellow]")
            queries = [DEMO_QUERIES[0]]

    asyncio.run(_run(queries))


if __name__ == "__main__":
    main()
