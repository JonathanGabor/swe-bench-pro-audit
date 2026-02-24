#!/usr/bin/env python3
"""
SWE-bench Pro Test Coverage Auditor

This script audits test coverage for SWE-bench Pro instances by having an LLM evaluate
whether the test cases (fail_to_pass, pass_to_pass) adequately verify the requirements
specified in the problem statement.

Usage:
    python test_audit.py --limit 5                    # Audit first 5 instances
    python test_audit.py --instance instance_XXX      # Audit a specific instance
    python test_audit.py --parallel 10                # Run 10 parallel workers
    python test_audit.py --provider openai            # Use OpenAI instead of Anthropic
    python test_audit.py --skip-tests                 # Skip including test patch
"""

import argparse
import ast
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic
from datasets import load_dataset
from openai import OpenAI


@dataclass
class AuditResult:
    instance_id: str
    rating: int | None
    test_strictness: str | None  # "lenient", "strict", "both", or "ok" - are tests too lenient/strict?
    lenient_source: str | None  # "issue", "requirements", "both", or "none" - where does leniency come from?
    prompt: str
    full_response: str
    reasoning: str | None = None


def extract_rating(response_text: str) -> int | None:
    """Extract the coverage rating from the response text."""
    match = re.search(r"Coverage rating:\s*(\d)", response_text, re.IGNORECASE)
    if match:
        rating = int(match.group(1))
        if 1 <= rating <= 5:
            return rating
    return None


def extract_test_strictness(response_text: str) -> str | None:
    """Extract test strictness assessment (lenient, strict, both, or ok)."""
    match = re.search(r"Test strictness:\s*(lenient|strict|both|ok)", response_text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None


def extract_lenient_source(response_text: str) -> str | None:
    """Extract where test leniency comes from (issue, requirements, both, or none)."""
    match = re.search(r"Lenient source:\s*(issue|requirements|both|none)", response_text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None


def build_audit_prompt(
    instance: dict,
    skip_tests: bool = False,
) -> tuple[str, str]:
    """
    Build the audit prompt for an instance.

    Args:
        instance: The instance data from the dataset
        skip_tests: If True, skip including the test patch

    Returns:
        Tuple of (instance_id, prompt)
    """
    instance_id = instance["instance_id"]

    # Get the separate fields - we show them separately so auditor can see what's original vs added
    original_problem_statement = instance.get("problem_statement", "")
    requirements_field = instance.get("requirements", "")
    interface_field = instance.get("interface", "")

    # Get test expectations
    fail_to_pass = instance.get("fail_to_pass", [])
    pass_to_pass = instance.get("pass_to_pass", [])
    selected_test_files = instance.get("selected_test_files_to_run", [])

    # Parse test lists if they're strings (may be JSON or Python literal format)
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

    fail_to_pass = parse_list_field(fail_to_pass)
    pass_to_pass = parse_list_field(pass_to_pass)
    selected_test_files = parse_list_field(selected_test_files)

    # Get the test_patch - this contains the actual fail_to_pass tests
    # (fail_to_pass tests are NEW tests added as part of the solution)
    test_patch = instance.get("test_patch", "")
    test_file_contents = ""

    if not skip_tests and test_patch:
        # The test_patch is a git diff showing the new/modified tests
        test_file_contents = test_patch
        print(f"  Using test_patch ({len(test_patch)} chars)")

    # Format test expectations
    fail_to_pass_str = "\n".join(f"  - {t}" for t in fail_to_pass) if fail_to_pass else "  (none)"

    # Compress pass_to_pass: show count + sample if large list
    if not pass_to_pass:
        pass_to_pass_str = "  (none)"
    elif len(pass_to_pass) <= 10:
        pass_to_pass_str = "\n".join(f"  - {t}" for t in pass_to_pass)
    else:
        # Group by test file prefix and show summary
        test_files_count: dict[str, int] = {}
        for t in pass_to_pass:
            # Extract test file from "test/file.js | ..." format
            file_prefix = t.split(" | ")[0] if " | " in t else "other"
            test_files_count[file_prefix] = test_files_count.get(file_prefix, 0) + 1

        summary_lines = [f"  ({len(pass_to_pass)} tests total, grouped by file:)"]
        for file_prefix, count in sorted(test_files_count.items()):
            summary_lines.append(f"    - {file_prefix}: {count} tests")

        # Show a few examples
        summary_lines.append(f"  (Sample tests:)")
        for t in pass_to_pass[:5]:
            summary_lines.append(f"    - {t}")
        if len(pass_to_pass) > 5:
            summary_lines.append(f"    - ... and {len(pass_to_pass) - 5} more")

        pass_to_pass_str = "\n".join(summary_lines)

    # Build the test patch section (shows the actual test code)
    test_contents_section = ""
    if test_file_contents:
        test_contents_section = f"""
Test patch (new/modified test code that defines fail_to_pass tests):
```diff
{test_file_contents}
```
"""

    # Get the gold patch (the actual solution)
    gold_patch = instance.get("patch", "")
    gold_patch_section = ""
    if gold_patch:
        # Truncate if very long
        if len(gold_patch) > 15000:
            gold_patch_section = f"""
Gold patch (the reference solution - truncated):
```diff
{gold_patch[:15000]}
... [truncated, {len(gold_patch) - 15000} more characters]
```
"""
        else:
            gold_patch_section = f"""
Gold patch (the reference solution):
```diff
{gold_patch}
```
"""

    prompt = f"""You are auditing test cases for a software engineering benchmark.

## Background

In SWE-bench Pro, an AI agent sees:
1. **Problem Statement** - The original GitHub issue
2. **Requirements** - What the solution must do (often derived from the gold patch)
3. **New Interfaces** - APIs to implement (also derived from gold patch)

The agent does NOT see the tests or gold patch. It must implement a solution based only on the problem statement, requirements, and interfaces.

IMPORTANT: The "Requirements" and "New Interfaces" were often generated by looking at the gold patch, not purely from the original issue. This means they may include implementation details that weren't in the original problem.

## Your Task

Evaluate whether the TESTS are appropriate for this task. We care about two things:

### 1. Are the tests TOO LENIENT?

Tests are **too lenient** if an incomplete or incorrect solution could pass them.

Ask: "Could an agent implement only part of the requirements and still pass all tests?"

Examples of leniency:
- Requirements say "implement function X" but no test calls function X
- Requirements describe 5 behaviors but only 2 are tested
- Tests only check happy path, not error handling mentioned in requirements

### 2. Are the tests TOO STRICT?

Tests are **too strict** if they require behavior NOT described in the requirements.

Ask: "Could an agent correctly implement ALL the requirements but still fail tests?"

Examples of strictness:
- Tests check for specific error messages not mentioned in requirements
- Tests require a function signature not specified in interfaces
- Tests verify internal implementation details not in requirements

**IMPORTANT**: The gold patch implementing extra functionality is NOT a problem if the tests don't require it. We only care whether an agent following the requirements would pass or fail the tests.

## Sources of Leniency

If tests are too lenient, identify WHERE the gap comes from:

**ISSUE**: The original problem statement describes behavior that isn't tested.
- This is a genuine test coverage gap in the benchmark

**REQUIREMENTS**: The "Requirements" section added scope that isn't tested.
- The requirements promise features (derived from gold patch) that have no tests
- This is "requirements inflation" - extra promises without verification

**BOTH**: Gaps from both sources.

**NONE**: Tests are not too lenient, or source is unclear.

## Rating Scale (1-5)

Rate how well the tests match the requirements:
- 5: Excellent - Tests verify exactly what's in requirements, no more, no less
- 4: Good - Minor gaps or extra checks, but mostly aligned
- 3: Adequate - Some issues, but core requirements are testable
- 2: Poor - Significant mismatch between requirements and what tests verify
- 1: Very poor - Tests are mostly useless for verifying the requirements

---

## Original Problem Statement (from GitHub issue):
{original_problem_statement}

## Requirements (may include details derived from gold patch):
{requirements_field if requirements_field else "(none specified)"}

## New Interfaces (derived from gold patch):
{interface_field if interface_field else "(none specified)"}

## Tests that must PASS after the fix (fail_to_pass):
{fail_to_pass_str}

## Tests that must REMAIN passing (pass_to_pass):
{pass_to_pass_str}
{test_contents_section}{gold_patch_section}
---

## Response Format

Provide your analysis, then end with EXACTLY these three lines:
Test strictness: [lenient/strict/both/ok]
Lenient source: [issue/requirements/both/none]
Coverage rating: [1-5]

Do not include any text after the coverage rating line."""

    return instance_id, prompt


def audit_instance(
    instance: dict,
    client: OpenAI | Anthropic,
    provider: str,
    skip_tests: bool = False,
) -> AuditResult | None:
    """Audit a single SWE-bench Pro instance and return the result."""
    instance_id = instance["instance_id"]
    print(f"Auditing instance: {instance_id}")

    instance_id, prompt = build_audit_prompt(instance, skip_tests)

    print("  Sending to auditor LLM...")
    thinking_text = None
    try:
        if provider == "anthropic":
            response = client.messages.create(
                model="claude-opus-4-5-20251101",
                max_tokens=16000,
                thinking={"type": "enabled", "budget_tokens": 10000},
                messages=[{"role": "user", "content": prompt}],
            )
            response_text = ""
            for block in response.content:
                if block.type == "thinking":
                    thinking_text = block.thinking
                if block.type == "text":
                    response_text = block.text
        else:
            response = client.responses.create(
                model="gpt-5.2-2025-12-11",
                input=prompt,
                reasoning={"effort": "medium"},
            )
            response_text = response.output_text
    except Exception as e:
        print(f"  ERROR calling LLM for {instance_id}: {e}")
        return None

    rating = extract_rating(response_text)
    test_strictness = extract_test_strictness(response_text)
    lenient_source = extract_lenient_source(response_text)

    return AuditResult(
        instance_id=instance_id,
        rating=rating,
        test_strictness=test_strictness,
        lenient_source=lenient_source,
        prompt=prompt,
        full_response=response_text,
        reasoning=thinking_text,
    )


def append_result(result: AuditResult, run_dir: Path) -> None:
    """Append a single audit result to the output files."""
    # Append to audit.txt
    audit_file = run_dir / "audit.txt"
    with open(audit_file, "a") as f:
        f.write(f"{'=' * 60}\n")
        f.write(f"Instance: {result.instance_id}\n")
        f.write(
            f"Rating: {result.rating if result.rating else 'FAILED TO EXTRACT'}\n"
        )
        f.write(
            f"Test strictness: {result.test_strictness if result.test_strictness else 'FAILED TO EXTRACT'}\n"
        )
        f.write(
            f"Lenient source: {result.lenient_source if result.lenient_source else 'FAILED TO EXTRACT'}\n"
        )
        f.write(f"{'=' * 60}\n\n")
        f.write(result.full_response)
        f.write("\n\n")

    # Append to prompts.txt
    prompts_file = run_dir / "prompts.txt"
    with open(prompts_file, "a") as f:
        f.write(f"{'=' * 60}\n")
        f.write(f"Instance: {result.instance_id}\n")
        f.write(f"{'=' * 60}\n\n")
        f.write(result.prompt)
        f.write("\n\n")

    # Update ratings.json (read, update, write)
    ratings_file = run_dir / "ratings.json"
    if ratings_file.exists():
        with open(ratings_file, "r") as f:
            ratings_data = json.load(f)
    else:
        ratings_data = {}
    ratings_data[result.instance_id] = {
        "rating": result.rating,
        "test_strictness": result.test_strictness,
        "lenient_source": result.lenient_source,
    }
    with open(ratings_file, "w") as f:
        json.dump(ratings_data, f, indent=2, sort_keys=True)


def write_final_stats(results: list[AuditResult], run_dir: Path) -> None:
    """Write final summary statistics."""
    timestamp = run_dir.name

    valid_ratings = [r.rating for r in results if r.rating is not None]
    valid_strictness = [r.test_strictness for r in results if r.test_strictness is not None]
    valid_lenient_sources = [r.lenient_source for r in results if r.lenient_source is not None]

    # Count test strictness categories
    strictness_counts = {
        "lenient": sum(1 for t in valid_strictness if t == "lenient"),
        "strict": sum(1 for t in valid_strictness if t == "strict"),
        "both": sum(1 for t in valid_strictness if t == "both"),
        "ok": sum(1 for t in valid_strictness if t == "ok"),
    }

    # Count sources of leniency
    lenient_source_counts = {
        "issue": sum(1 for s in valid_lenient_sources if s == "issue"),
        "requirements": sum(1 for s in valid_lenient_sources if s == "requirements"),
        "both": sum(1 for s in valid_lenient_sources if s == "both"),
        "none": sum(1 for s in valid_lenient_sources if s == "none"),
    }

    # Calculate percentage with issues
    total_with_issues = strictness_counts["lenient"] + strictness_counts["strict"] + strictness_counts["both"]
    pct_with_issues = (total_with_issues / len(valid_strictness) * 100) if valid_strictness else 0

    # Calculate percentage where requirements inflation is involved
    reqs_inflation_count = lenient_source_counts["requirements"] + lenient_source_counts["both"]
    pct_reqs_inflation = (reqs_inflation_count / len(valid_lenient_sources) * 100) if valid_lenient_sources else 0

    stats = {
        "timestamp": timestamp,
        "total_instances": len(results),
        "successful_audits": len(valid_ratings),
        "failed_to_extract": len(results) - len(valid_ratings),
        "ratings_distribution": {i: valid_ratings.count(i) for i in range(1, 6)},
        "average_rating": sum(valid_ratings) / len(valid_ratings)
        if valid_ratings
        else None,
        "min_rating": min(valid_ratings) if valid_ratings else None,
        "max_rating": max(valid_ratings) if valid_ratings else None,
        "test_strictness_distribution": strictness_counts,
        "pct_with_test_issues": round(pct_with_issues, 1),
        "lenient_source_distribution": lenient_source_counts,
        "pct_requirements_inflation": round(pct_reqs_inflation, 1),
    }

    stats_file = run_dir / "stats.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)

    # Print summary to console
    print(f"\n{'=' * 60}")
    print("AUDIT SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total instances audited: {stats['total_instances']}")
    print(f"Successful audits: {stats['successful_audits']}")
    print(f"Failed to extract rating: {stats['failed_to_extract']}")
    if valid_ratings:
        print(f"Average rating: {stats['average_rating']:.2f}")
        print(f"Rating distribution: {stats['ratings_distribution']}")
    print("\nTest Strictness Distribution:")
    print(f"  Too lenient: {strictness_counts['lenient']} (incomplete solution could pass)")
    print(f"  Too strict:  {strictness_counts['strict']} (correct solution could fail)")
    print(f"  Both:        {strictness_counts['both']}")
    print(f"  OK:          {strictness_counts['ok']}")
    print(f"  % with issues: {pct_with_issues:.1f}%")
    print("\nSource of Leniency (where tests are too lenient):")
    print(f"  From issue:         {lenient_source_counts['issue']}")
    print(f"  From requirements:  {lenient_source_counts['requirements']} (requirements inflation)")
    print(f"  Both sources:       {lenient_source_counts['both']}")
    print(f"  None/N/A:           {lenient_source_counts['none']}")
    print(f"  % with reqs inflation: {pct_reqs_inflation:.1f}%")
    print(f"\nResults saved to: {run_dir}")
    print("  - audit.txt")
    print("  - prompts.txt")
    print("  - ratings.json")
    print("  - stats.json")


def main():
    parser = argparse.ArgumentParser(description="Audit SWE-bench Pro test coverage")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of instances to audit",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Run on a specific instance by ID",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "anthropic"],
        default="anthropic",
        help="LLM provider to use (default: anthropic)",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip including the test patch in the prompt",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle instances before selecting (useful with --limit)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the prompt without calling the LLM (for debugging)",
    )
    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)

    # Load dataset
    print("Loading SWE-bench Pro dataset...")
    dataset = load_dataset("ScaleAI/SWE-bench_Pro", split="test")
    instances = list(dataset)
    print(f"Loaded {len(instances)} instances")

    # Filter/select instances
    if args.instance:
        instances = [i for i in instances if i["instance_id"] == args.instance]
        if not instances:
            print(f"Instance not found: {args.instance}")
            print("Available instances (first 10):")
            sample = list(dataset)[:10]
            for i in sample:
                print(f"  - {i['instance_id']}")
            return
        print(f"Running on instance: {args.instance}")
    else:
        if args.shuffle:
            random.shuffle(instances)
        if args.limit:
            instances = instances[: args.limit]
            print(f"Limiting to {args.limit} instances")

    results: list[AuditResult] = []

    # Handle dry-run mode
    if args.dry_run:
        print("DRY RUN MODE - printing prompts without calling LLM\n")
        for instance in instances:
            instance_id = instance["instance_id"]
            print(f"{'=' * 60}")
            print(f"Instance: {instance_id}")
            print(f"{'=' * 60}")
            _, prompt = build_audit_prompt(instance, args.skip_tests)
            print(prompt)
            print("\n")
        return

    print(f"Using provider: {args.provider}")
    if args.skip_tests:
        print("Skipping test patch in prompts")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent / "audit_results"
    run_dir = output_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving results to: {run_dir}")

    # Lock for thread-safe file writes
    write_lock = threading.Lock()

    def create_client() -> OpenAI | Anthropic:
        if args.provider == "anthropic":
            return Anthropic()
        return OpenAI()

    if args.parallel > 1:
        print(f"Running with {args.parallel} parallel workers")

        def audit_with_client(instance: dict) -> AuditResult | None:
            client = create_client()
            return audit_instance(
                instance,
                client,
                args.provider,
                args.skip_tests,
            )

        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = {executor.submit(audit_with_client, i): i for i in instances}
            for future in as_completed(futures):
                result = future.result()
                if result:
                    results.append(result)
                    with write_lock:
                        append_result(result, run_dir)
        # Sort results by instance_id for consistent output
        results.sort(key=lambda r: r.instance_id)
    else:
        client = create_client()
        for instance in instances:
            result = audit_instance(
                instance,
                client,
                args.provider,
                args.skip_tests,
            )
            if result:
                results.append(result)
                append_result(result, run_dir)

    if results:
        write_final_stats(results, run_dir)
    else:
        print("No instances were successfully audited.")


if __name__ == "__main__":
    main()
