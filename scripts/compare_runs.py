"""Compare two evaluation runs question by question and write a Markdown report.

    python scripts/compare_runs.py results/baseline_<...>.jsonl results/agent_<...>.jsonl \
        --names baseline agent --out results/comparison.md
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.evaluate import read_records  # noqa: E402
from agentic_rag.report import comparison_report  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--names", nargs=2, default=["A", "B"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = comparison_report(read_records(args.run_a), args.names[0], read_records(args.run_b), args.names[1])
    args.out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
