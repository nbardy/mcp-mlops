#!/usr/bin/env python3
"""Debug tail_until to see why it's not finding URLs."""

import re
import time
import subprocess
from pathlib import Path

MODAL_URL_REGEX = re.compile(r"https?://modal\\.com/apps/[^\s]+")

def tail_until_debug(log_path, regex, timeout):
    """Debug version with prints."""
    print(f"[tail_until] Starting, log_path={log_path}, timeout={timeout}s")
    print(f"[tail_until] Regex type: {type(regex)}")
    print(f"[tail_until] Regex pattern: {regex.pattern if hasattr(regex, 'pattern') else 'N/A'}")

    # Check file exists
    t0 = time.time()
    while time.time() - t0 < 5.0:
        if log_path.exists():
            print(f"[tail_until] File exists after {time.time()-t0:.2f}s")
            break
        time.sleep(0.1)
    else:
        print("[tail_until] File does not exist after 5s, returning None")
        return None, []

    # Wait for content
    t1 = time.time()
    while time.time() - t1 < 10.0:
        try:
            size = log_path.stat().st_size
            if size > 0:
                print(f"[tail_until] File has {size} bytes after {time.time()-t1:.2f}s")
                break
        except FileNotFoundError:
            pass
        time.sleep(0.1)
    else:
        print(f"[tail_until] File still empty after 10s")

    # Read and search
    position = 0
    t2 = time.time()
    iterations = 0
    while time.time() - t2 < timeout:
        iterations += 1
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(position)
                chunk = f.read()
                if chunk:
                    old_pos = position
                    new_pos = f.tell()
                    print(f"[tail_until] iter={iterations}, read {len(chunk)} bytes, old_pos={old_pos}, new_pos={new_pos}")
                    position = new_pos
                    lines = chunk.splitlines()
                    if iterations == 1:
                        print(f"  Chunk content: {repr(chunk[:200])}")
                    for i, line in enumerate(lines):
                        if i < 3 and iterations == 1:  # Show first few lines on first iteration
                            print(f"  Line {i}: {repr(line[:100])}")
                        if i == 1 and iterations == 1:  # Test regex on line 1
                            print(f"  Testing regex on line 1...")
                            print(f"  Regex pattern: {regex.pattern}")
                            test_match = regex.search(line)
                            print(f"  Match result: {test_match}")
                        match = regex.search(line)
                        if match:
                            print(f"[tail_until] FOUND MATCH on line {i}: {match.group(0)}")
                            return match.group(0), []
                    print(f"[tail_until] No match in {len(lines)} lines")
        except Exception as e:
            print(f"[tail_until] Error: {e}")
        time.sleep(0.2)

    print(f"[tail_until] Timeout after {timeout}s, {iterations} iterations")
    return None, []


# Launch a real job and tail it
print("Launching modal job...")
log_file = Path("/tmp/debug_modal.log")
log_file.unlink(missing_ok=True)

proc = subprocess.Popen(
    ["modal", "run", "linear_training.py::main", "--steps", "10"],
    stdout=open(log_file, "w", buffering=1),
    stderr=subprocess.STDOUT,
    text=True,
)

print(f"Process started with PID {proc.pid}")
print(f"Tailing {log_file}...")

result, _ = tail_until_debug(log_file, MODAL_URL_REGEX, 30.0)

print(f"\n{'='*60}")
print(f"Result: {result}")
print(f"{'='*60}")

# Show actual file content
print("\nActual file content:")
if log_file.exists():
    with open(log_file) as f:
        print(f.read()[:500])
