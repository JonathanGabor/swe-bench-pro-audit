"""
Utility functions for SWE-bench Pro test auditing.

Provides functions to:
- Fetch test file contents from GitHub (preferred, fast)
- Extract specific test cases from files
- Extract container filesystem information from Docker images (fallback)
- Truncate long content for LLM context limits
"""

import os
import re
import subprocess
import urllib.request
import urllib.error
from typing import List


def truncate_content(content: str, max_length: int = 20000) -> str:
    """Truncate content to max_length, keeping beginning and end."""
    if len(content) > max_length:
        return (
            content[: max_length // 2]
            + "\n...[truncated]...\n"
            + content[-(max_length // 2) :]
        )
    return content


# Binary extensions to skip when reading files
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg",
    ".mp4", ".avi", ".mov", ".webm",
    ".mp3", ".wav", ".ogg",
    ".pt", ".pth", ".bin", ".pkl", ".pickle",
    ".tar", ".gz", ".zip", ".7z", ".rar",
    ".woff", ".woff2", ".ttf", ".eot",
    ".pdf", ".doc", ".docx",
    ".pyc", ".pyo", ".so", ".dll", ".dylib",
    ".min.js", ".min.css",
}


def get_file_from_github(repo: str, commit: str, filepath: str) -> str | None:
    """
    Fetch a single file from GitHub using the raw content URL.

    Args:
        repo: Repository in "owner/repo" format (e.g., "NodeBB/NodeBB")
        commit: Commit hash
        filepath: Path to file within the repo

    Returns:
        File contents as string, or None if not found
    """
    # Construct raw GitHub URL
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{filepath}"

    # Get GitHub token if available for higher rate limits
    github_token = os.environ.get("GITHUB_TOKEN")

    request = urllib.request.Request(url)
    if github_token:
        request.add_header("Authorization", f"token {github_token}")

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    except urllib.error.URLError:
        return None


def parse_fail_to_pass_entry(entry: str) -> tuple[str | None, str]:
    """
    Parse a fail_to_pass test entry to extract file path and test name.

    Formats:
    - JS (Mocha): "test/file.js | describe path test/other/file.js::test name"
      Note: The describe path may reference another file where tests are defined
    - Python (pytest): "path/to/test.py::ClassName::method_name"
    - Go: "TestFunctionName" or "TestFunc/subtest"

    Returns:
        Tuple of (filepath or None, test_name)
    """
    entry = entry.strip()

    # JS Mocha format: "file | describe::test_name"
    if " | " in entry:
        parts = entry.split(" | ", 1)
        filepath = parts[0].strip()
        test_part = parts[1]

        # Check if describe path contains another file reference (e.g., "Test database test/database/keys.js::test name")
        # Look for paths like test/xxx.js in the describe part
        import re
        file_in_describe = re.search(r'(test/[^\s:]+\.js)', test_part)
        if file_in_describe:
            # Use the referenced file instead
            filepath = file_in_describe.group(1)

        # Extract just the test name after the last ::
        if "::" in test_part:
            test_name = test_part.split("::")[-1].strip()
        else:
            test_name = test_part.strip()
        return filepath, test_name

    # Python pytest format: "path/to/test.py::Class::method"
    if "::" in entry:
        parts = entry.split("::")
        filepath = parts[0] if parts[0].endswith(".py") else None
        test_name = parts[-1]  # Last part is the test method/function
        return filepath, test_name

    # Go format: just "TestFunctionName" or "TestFunc/subtest"
    if entry.startswith("Test"):
        # Extract the base test name (before any /)
        test_name = entry.split("/")[0]
        return None, test_name

    # Unknown format - return as-is
    return None, entry


def extract_test_block(content: str, test_name: str, lang: str) -> str | None:
    """
    Extract a test block from file content by searching for the test name.

    Args:
        content: The full file content
        test_name: The test name to search for
        lang: Language hint ("js", "py", "go", or "unknown")

    Returns:
        The extracted test block, or None if not found
    """
    lines = content.split("\n")

    # Escape special regex characters in test name, but allow flexible quoting
    escaped_name = re.escape(test_name)
    # Allow for slight variations in quotes and escaping
    escaped_name = escaped_name.replace(r"\'", r"['\"]?")

    # Find the line containing the test name
    start_idx = None
    for i, line in enumerate(lines):
        if test_name in line or re.search(escaped_name, line):
            start_idx = i
            break

    if start_idx is None:
        return None

    # Extract context: the test block
    if lang == "js":
        # For JS, find the it(...) block - look for closing });
        # Simple heuristic: find matching braces
        return _extract_js_block(lines, start_idx)
    elif lang == "py":
        # For Python, extract the function/method
        return _extract_python_block(lines, start_idx)
    elif lang == "go":
        # For Go, extract the function
        return _extract_go_block(lines, start_idx)
    else:
        # Unknown - just return some context lines
        start = max(0, start_idx - 2)
        end = min(len(lines), start_idx + 30)
        return "\n".join(lines[start:end])


def _extract_js_block(lines: List[str], start_idx: int) -> str:
    """Extract a JavaScript it() or test() block."""
    # Go back to find the start of the it/test block
    block_start = start_idx
    for i in range(start_idx, max(0, start_idx - 5), -1):
        line = lines[i].strip()
        if line.startswith("it(") or line.startswith("it (") or \
           line.startswith("test(") or line.startswith("test ("):
            block_start = i
            break

    # Count braces to find the end
    brace_count = 0
    started = False
    block_end = start_idx

    for i in range(block_start, min(len(lines), block_start + 100)):
        line = lines[i]
        for char in line:
            if char == "{":
                brace_count += 1
                started = True
            elif char == "}":
                brace_count -= 1

        if started and brace_count == 0:
            block_end = i
            break

    # Include a bit of context before
    context_start = max(0, block_start - 2)
    return "\n".join(lines[context_start:block_end + 1])


def _extract_python_block(lines: List[str], start_idx: int) -> str:
    """Extract a Python test function or method."""
    # Find the def line
    def_idx = start_idx
    for i in range(start_idx, max(0, start_idx - 5), -1):
        if lines[i].strip().startswith("def ") or lines[i].strip().startswith("async def "):
            def_idx = i
            break

    # Get the indentation level
    def_line = lines[def_idx]
    indent = len(def_line) - len(def_line.lstrip())

    # Find the end of the function (next line at same or lower indent that's not blank)
    end_idx = def_idx + 1
    for i in range(def_idx + 1, min(len(lines), def_idx + 100)):
        line = lines[i]
        if line.strip() == "":
            continue
        line_indent = len(line) - len(line.lstrip())
        if line_indent <= indent and line.strip() != "":
            end_idx = i
            break
        end_idx = i + 1

    # Include decorator if present
    context_start = def_idx
    for i in range(def_idx - 1, max(0, def_idx - 5), -1):
        if lines[i].strip().startswith("@"):
            context_start = i
        elif lines[i].strip() != "":
            break

    return "\n".join(lines[context_start:end_idx])


def _extract_go_block(lines: List[str], start_idx: int) -> str:
    """Extract a Go test function."""
    # Find the func line
    func_idx = start_idx
    for i in range(start_idx, max(0, start_idx - 3), -1):
        if lines[i].strip().startswith("func "):
            func_idx = i
            break

    # Count braces to find the end
    brace_count = 0
    started = False
    end_idx = func_idx

    for i in range(func_idx, min(len(lines), func_idx + 200)):
        line = lines[i]
        for char in line:
            if char == "{":
                brace_count += 1
                started = True
            elif char == "}":
                brace_count -= 1

        if started and brace_count == 0:
            end_idx = i
            break

    return "\n".join(lines[func_idx:end_idx + 1])


def get_fail_to_pass_tests_from_github(
    repo: str,
    commit: str,
    test_files: List[str],
    fail_to_pass: List[str],
    max_length: int = 30000,
) -> str:
    """
    Fetch and extract only the specific fail_to_pass test cases from GitHub.

    Args:
        repo: Repository in "owner/repo" format
        commit: Commit hash to fetch from
        test_files: List of test file paths (for fetching)
        fail_to_pass: List of fail_to_pass test entries
        max_length: Maximum total length of output

    Returns:
        String containing the extracted test cases
    """
    if not fail_to_pass:
        return ""

    # Parse fail_to_pass entries to get file paths and test names
    tests_by_file: dict[str, list[str]] = {}
    tests_without_file: list[str] = []

    for entry in fail_to_pass:
        filepath, test_name = parse_fail_to_pass_entry(entry)
        if filepath:
            if filepath not in tests_by_file:
                tests_by_file[filepath] = []
            tests_by_file[filepath].append(test_name)
        else:
            tests_without_file.append(test_name)

    # If we have tests without explicit files, use test_files list
    if tests_without_file and test_files:
        # Put these in all test files (we'll search for them)
        for tf in test_files:
            tf = tf.lstrip("/")
            if tf not in tests_by_file:
                tests_by_file[tf] = []
            tests_by_file[tf].extend(tests_without_file)

    contents = []
    total_length = 0

    for filepath, test_names in tests_by_file.items():
        filepath = filepath.lstrip("/")

        # Skip binary files
        if any(filepath.lower().endswith(ext) for ext in BINARY_EXTENSIONS):
            continue

        # Determine language
        if filepath.endswith(".js") or filepath.endswith(".ts"):
            lang = "js"
        elif filepath.endswith(".py"):
            lang = "py"
        elif filepath.endswith(".go"):
            lang = "go"
        else:
            lang = "unknown"

        try:
            file_content = get_file_from_github(repo, commit, filepath)
            if file_content is None:
                contents.append(f"=== {filepath} === (not found)")
                continue

            # Extract each test
            extracted_tests = []
            for test_name in test_names:
                test_block = extract_test_block(file_content, test_name, lang)
                if test_block:
                    extracted_tests.append(f"// Test: {test_name}\n{test_block}")
                else:
                    extracted_tests.append(f"// Test: {test_name} (not found in file)")

            if extracted_tests:
                file_section = f"=== {filepath} ===\n" + "\n\n".join(extracted_tests)

                # Check length limit
                if total_length + len(file_section) > max_length:
                    contents.append(f"=== {filepath} === (skipped, length limit reached)")
                    break

                contents.append(file_section)
                total_length += len(file_section)

        except Exception as e:
            contents.append(f"=== {filepath} === (error: {e})")

    return "\n\n".join(contents)


def get_test_files_from_github(
    repo: str,
    commit: str,
    test_files: List[str],
    max_length: int = 30000,
) -> str:
    """
    Fetch test file contents from GitHub.

    Args:
        repo: Repository in "owner/repo" format
        commit: Commit hash to fetch from
        test_files: List of test file paths (relative to repo root)
        max_length: Maximum total length of output

    Returns:
        String containing test file contents
    """
    if not test_files:
        return ""

    contents = []
    total_length = 0

    for test_file in test_files:
        # Remove leading slash if present
        filepath = test_file.lstrip("/")

        # Skip binary files
        if any(filepath.lower().endswith(ext) for ext in BINARY_EXTENSIONS):
            continue

        try:
            content = get_file_from_github(repo, commit, filepath)

            if content is None:
                contents.append(f"=== {filepath} === (not found)")
                continue

            # Truncate individual files
            content = truncate_content(content, max_length=10000)
            file_content = f"=== {filepath} ===\n{content}"

            # Check if we'd exceed max length
            if total_length + len(file_content) > max_length:
                contents.append(f"=== {filepath} === (skipped, length limit reached)")
                break

            contents.append(file_content)
            total_length += len(file_content)

        except Exception as e:
            contents.append(f"=== {filepath} === (error: {e})")

    return "\n\n".join(contents)


# =============================================================================
# Docker-based functions (fallback)
# =============================================================================

def get_container_contents(image_name: str, max_files: int = 30) -> str:
    """
    Pull the Docker image and extract filesystem information.

    Focuses on the /app directory where the repository is cloned.
    """
    try:
        # Pull the image first
        print(f"    Pulling image: {image_name}")
        pull_result = subprocess.run(
            ["docker", "pull", image_name],
            capture_output=True,
            timeout=300,
            check=False,
        )
        if pull_result.returncode != 0:
            return f"(failed to pull image: {pull_result.stderr.decode()[:500]})"

        # Get the file tree of /app directory (where repo is cloned)
        # Note: entrypoint is /bin/bash, so we pass commands via -c
        print("    Inspecting container filesystem...")
        find_cmd = (
            "find /app -maxdepth 4 -type f "
            "-not -path '*/node_modules/*' "
            "-not -path '*/.git/*' "
            "-not -path '*/vendor/*' "
            "-not -path '*/__pycache__/*' "
            "-not -path '*/dist/*' "
            "-not -path '*/build/*' "
            "-not -path '*/.cache/*' "
            "2>/dev/null"
        )
        tree_result = subprocess.run(
            ["docker", "run", "--rm", image_name, "-c", find_cmd],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        file_tree = tree_result.stdout.strip()

        if not file_tree:
            return "(no files found in /app)"

        # Filter and prioritize files
        all_files = file_tree.split("\n")
        relevant_files = []

        for filepath in all_files:
            filename = filepath.rsplit("/", 1)[-1] if "/" in filepath else filepath

            # Skip hidden files and binary extensions
            if filename.startswith("."):
                continue
            if any(filepath.lower().endswith(ext) for ext in BINARY_EXTENSIONS):
                continue

            relevant_files.append(filepath)

        # Prioritize certain file types
        priority_files = []
        other_files = []

        priority_patterns = [
            "README", "readme",
            "package.json", "pyproject.toml", "setup.py", "Cargo.toml",
            "test", "spec", "_test", ".test",
        ]

        for f in relevant_files:
            if any(p in f for p in priority_patterns):
                priority_files.append(f)
            else:
                other_files.append(f)

        # Combine with priorities first, limit total
        selected_files = (priority_files + other_files)[:100]

        # Read contents of key files
        file_contents = []
        files_to_read = []

        readable_extensions = [
            ".py", ".js", ".ts", ".jsx", ".tsx",
            ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp",
            ".sh", ".bash",
            ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg",
            ".md", ".txt", ".rst",
            ".r", ".R",
            ".rb", ".php",
            ".sql",
        ]

        for f in selected_files:
            if any(f.endswith(ext) for ext in readable_extensions):
                files_to_read.append(f)

        # Read up to max_files
        for filepath in files_to_read[:max_files]:
            try:
                content_result = subprocess.run(
                    ["docker", "run", "--rm", image_name, "-c", f"cat '{filepath}'"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if content_result.returncode == 0 and content_result.stdout.strip():
                    content = content_result.stdout
                    # Truncate individual files
                    content = truncate_content(content, max_length=5000)
                    file_contents.append(f"=== {filepath} ===\n{content}")
            except subprocess.TimeoutExpired:
                continue

        # Build the container info string
        container_info = "FILE TREE (/app directory, excluding node_modules, .git, etc.):\n"
        container_info += "\n".join(selected_files[:50]) if selected_files else "(no relevant files found)"

        if file_contents:
            container_info += "\n\nFILE CONTENTS:\n"
            container_info += "\n\n".join(file_contents)

        return truncate_content(container_info, max_length=50000)

    except subprocess.TimeoutExpired:
        return "(timeout while inspecting container)"
    except Exception as e:
        return f"(error inspecting container: {e})"


def get_test_file_contents_from_docker(
    image_name: str,
    test_files: List[str],
    max_length: int = 30000,
) -> str:
    """
    Extract the contents of specific test files from the container.

    Args:
        image_name: Docker image URI
        test_files: List of test file paths (relative to /app)
        max_length: Maximum total length of output

    Returns:
        String containing test file contents
    """
    if not test_files:
        return ""

    contents = []
    total_length = 0

    for test_file in test_files:
        # Ensure path starts with /app if not absolute
        if not test_file.startswith("/"):
            test_file = f"/app/{test_file}"

        try:
            result = subprocess.run(
                ["docker", "run", "--rm", image_name, "-c", f"cat '{test_file}'"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )

            if result.returncode == 0 and result.stdout.strip():
                content = result.stdout
                # Truncate individual files
                content = truncate_content(content, max_length=10000)

                file_content = f"=== {test_file} ===\n{content}"

                # Check if we'd exceed max length
                if total_length + len(file_content) > max_length:
                    contents.append(f"=== {test_file} === (skipped, length limit reached)")
                    break

                contents.append(file_content)
                total_length += len(file_content)
        except subprocess.TimeoutExpired:
            contents.append(f"=== {test_file} === (timeout reading file)")
        except Exception as e:
            contents.append(f"=== {test_file} === (error: {e})")

    return "\n\n".join(contents)
