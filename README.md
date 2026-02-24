# SWE-Bench Pro Audit

An LLM-based audit of test quality in [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro), a software engineering benchmark for AI agents.

## Key Findings

We audited 100 random SWE-bench Pro instances and found pervasive test quality issues:

- **83%** of instances had test coverage problems (too lenient, too strict, or both)
- Average test-requirements alignment: **3.01 / 5**

| Rating | Count |
|--------|-------|
| 5 (Excellent) | 1 |
| 4 (Good) | 23 |
| 3 (Adequate) | 52 |
| 2 (Poor) | 24 |
| 1 (Very poor) | 0 |


## Methodology

Each instance is audited by an LLM (Claude Opus 4.5 with extended thinking) that receives:

- The original problem statement (GitHub issue)
- The requirements section
- The new interfaces section
- The fail-to-pass and pass-to-pass test lists
- The test patch (new/modified test code)
- The gold patch (reference solution)

The auditor evaluates each instance on three dimensions:

1. **Test strictness**: Are tests too lenient (incomplete solution could pass), too strict (correct solution could fail), both, or ok?
2. **Leniency source**: Does leniency come from gaps in the original issue, requirements inflation, both, or neither?
3. **Coverage rating (1-5)**: How well do the tests match the stated requirements?

Full audit results are in [audit_results/](audit_results/).

## Usage

```bash
# Install dependencies
uv sync

# Audit 5 random instances
python test_audit.py --limit 5 --shuffle

# Audit a specific instance
python test_audit.py --instance <instance_id>

# Run with parallel workers
python test_audit.py --limit 50 --parallel 10

# Dry run (print prompts without calling LLM)
python test_audit.py --limit 1 --dry-run

# Use OpenAI instead of Anthropic
python test_audit.py --provider openai
```

Requires `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in environment (or `.env`).

## Repo Structure

```
test_audit.py       # Main audit script
util.py             # Fetches test files from GitHub, extracts test blocks
view_dataset.py     # Interactive terminal viewer for browsing the dataset
audit_results/      # Saved audit runs (audit.txt, ratings.json, stats.json)
```
