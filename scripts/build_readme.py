"""Compatibility entry point: print a test summary; never rewrite the curated README."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    local = ROOT / "runtime_data" / "verification" / "run_summary.json"
    source = local if local.is_file() else ROOT / "reports" / "run_summary.json"
    summary = json.loads(source.read_text(encoding="utf-8"))
    print("# StudyRAG test summary")
    print(f"Source: {source.relative_to(ROOT).as_posix()}")
    print(f"Recorded: {summary['generated_at']}")
    print(f"Tests passed: {summary['tests_passed']} / {summary['tests_total']}")
    print("This test summary is not a new BGE or DeepSeek evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
