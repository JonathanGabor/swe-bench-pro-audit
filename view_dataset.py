#!/usr/bin/env python3
"""
SWE-bench Pro Dataset Viewer

An interactive terminal viewer for browsing SWE-bench Pro instances.
Shows task description, requirements, interfaces, and fail-to-pass test cases.

Usage:
    python view_dataset.py                    # Browse all instances
    python view_dataset.py --start 10         # Start at instance 10
    python view_dataset.py --instance foo     # Jump to instance containing "foo"
    python view_dataset.py --repo astropy     # Filter to repo containing "astropy"
"""

import argparse
import ast
import json
import sys

from datasets import load_dataset
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text


def parse_list_field(value):
    """Parse a field that might be a list, JSON string, or Python literal string."""
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    if not value or value == "[]":
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]


def truncate_test_patch(test_patch: str, max_lines: int = 50) -> str:
    """Truncate test patch to a reasonable preview length."""
    if not test_patch:
        return "(no test patch)"

    lines = test_patch.split('\n')
    if len(lines) <= max_lines:
        return test_patch

    return '\n'.join(lines[:max_lines]) + f"\n\n... [{len(lines) - max_lines} more lines]"


def display_instance(console: Console, instance: dict, index: int, total: int) -> None:
    """Display a single instance in a nice format."""
    console.clear()

    instance_id = instance["instance_id"]
    problem_statement = instance.get("problem_statement", "(no description)")
    requirements = instance.get("requirements", "(no requirements)")
    interface = instance.get("interface", "(no interface)")

    fail_to_pass = parse_list_field(instance.get("fail_to_pass", []))
    test_patch = instance.get("test_patch", "")

    # Header
    header = Text()
    header.append(f"Instance {index + 1}/{total}", style="bold cyan")
    header.append(" | ", style="dim")
    header.append(instance_id, style="bold yellow")
    console.print(Panel(header, style="blue"))

    # Problem Statement
    console.print()
    console.print("[bold magenta]== Problem Statement ==[/bold magenta]")
    console.print()
    # Render as markdown for better formatting
    console.print(Markdown(problem_statement))

    # Requirements
    console.print()
    console.print("[bold magenta]== Requirements ==[/bold magenta]")
    console.print()
    console.print(requirements)

    # New Interfaces
    console.print()
    console.print("[bold magenta]== New Interfaces Introduced ==[/bold magenta]")
    console.print()
    if interface and interface.strip():
        console.print(interface)
    else:
        console.print("[dim](none)[/dim]")

    # Fail-to-pass tests
    console.print()
    console.print("[bold magenta]== Fail-to-Pass Tests ==[/bold magenta]")
    console.print()
    if fail_to_pass:
        for i, test in enumerate(fail_to_pass, 1):
            console.print(f"  [green]{i}.[/green] {test}")
    else:
        console.print("[dim](none)[/dim]")

    # Test patch preview
    console.print()
    console.print("[bold magenta]== Test Code Preview (test_patch) ==[/bold magenta]")
    console.print()
    if test_patch:
        truncated = truncate_test_patch(test_patch)
        console.print(Syntax(truncated, "diff", theme="monokai", line_numbers=False))
    else:
        console.print("[dim](no test patch)[/dim]")

    # Navigation help
    console.print()
    console.print(Panel(
        "[bold]Navigation:[/bold] [cyan]n[/cyan]=next  [cyan]p[/cyan]=prev  "
        "[cyan]j[/cyan]=jump  [cyan]f[/cyan]=find  [cyan]t[/cyan]=toggle full tests  "
        "[cyan]q[/cyan]=quit",
        style="dim"
    ))


def display_full_tests(console: Console, instance: dict) -> None:
    """Display the full test patch without truncation."""
    console.clear()

    instance_id = instance["instance_id"]
    test_patch = instance.get("test_patch", "")

    console.print(Panel(f"Full Test Patch: {instance_id}", style="blue"))
    console.print()

    if test_patch:
        console.print(Syntax(test_patch, "diff", theme="monokai", line_numbers=True))
    else:
        console.print("[dim](no test patch)[/dim]")

    console.print()
    console.print("[dim]Press any key to return...[/dim]")


def get_key():
    """Get a single keypress from the user."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch


def main():
    parser = argparse.ArgumentParser(description="Browse SWE-bench Pro dataset")
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start at this instance index (0-based)",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Jump to instance containing this string in its ID",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="Filter to instances from repos containing this string",
    )
    args = parser.parse_args()

    console = Console()

    # Load dataset
    console.print("[dim]Loading SWE-bench Pro dataset...[/dim]")
    dataset = load_dataset("ScaleAI/SWE-bench_Pro", split="test")
    instances = list(dataset)
    console.print(f"[dim]Loaded {len(instances)} instances[/dim]")

    # Filter by repo if specified
    if args.repo:
        instances = [i for i in instances if args.repo.lower() in i["instance_id"].lower()]
        console.print(f"[dim]Filtered to {len(instances)} instances matching repo '{args.repo}'[/dim]")
        if not instances:
            console.print("[red]No instances found matching that repo.[/red]")
            return

    # Find starting index
    current_idx = args.start
    if args.instance:
        for i, inst in enumerate(instances):
            if args.instance.lower() in inst["instance_id"].lower():
                current_idx = i
                break
        else:
            console.print(f"[yellow]Instance '{args.instance}' not found, starting at 0[/yellow]")
            current_idx = 0

    current_idx = max(0, min(current_idx, len(instances) - 1))

    # Main loop
    while True:
        display_instance(console, instances[current_idx], current_idx, len(instances))

        key = get_key()

        if key in ('q', 'Q', '\x03'):  # q or Ctrl+C
            console.clear()
            console.print("[dim]Goodbye![/dim]")
            break
        elif key in ('n', 'N', ' ', '\x1b[C'):  # n, space, or right arrow
            current_idx = (current_idx + 1) % len(instances)
        elif key in ('p', 'P', '\x1b[D'):  # p or left arrow
            current_idx = (current_idx - 1) % len(instances)
        elif key in ('j', 'J'):  # jump to index
            console.print("\n[cyan]Jump to index (0-based): [/cyan]", end="")
            try:
                idx_str = input()
                idx = int(idx_str)
                if 0 <= idx < len(instances):
                    current_idx = idx
                else:
                    console.print(f"[red]Index out of range (0-{len(instances)-1})[/red]")
                    input("Press Enter to continue...")
            except (ValueError, EOFError):
                pass
        elif key in ('f', 'F'):  # find by instance ID
            console.print("\n[cyan]Search instance ID: [/cyan]", end="")
            try:
                search = input().strip().lower()
                if search:
                    for i, inst in enumerate(instances):
                        if search in inst["instance_id"].lower():
                            current_idx = i
                            break
                    else:
                        console.print(f"[red]No instance found matching '{search}'[/red]")
                        input("Press Enter to continue...")
            except EOFError:
                pass
        elif key in ('t', 'T'):  # toggle full test view
            display_full_tests(console, instances[current_idx])
            get_key()


if __name__ == "__main__":
    main()
