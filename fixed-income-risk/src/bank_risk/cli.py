"""Command line entry point."""

import argparse
from pathlib import Path

from .config import load_config
from .pipeline import analyze, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="固收组合风险研究")
    parser.add_argument("command", choices=["analyze"])
    parser.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    args = parser.parse_args()
    try:
        report = analyze(load_config(args.config))
        write_report(report, args.output)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"分析失败：{exc}\n")
    print(f"已写入 {args.output}；来源={report['provenance']['source']}，"
          f"价值={report['portfolio']['value']:,.2f} USD")


if __name__ == "__main__":
    main()
