"""Command line entry point."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .data import fetch_gsw, load_gsw
from .pipeline import analyze, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="固收组合风险研究")
    sub = parser.add_subparsers(dest="command", required=True)
    analysis = sub.add_parser("analyze", help="估值、风险和情景分析")
    analysis.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    analysis.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    analysis.add_argument("--source", choices=["synthetic", "gsw"], default="synthetic")
    analysis.add_argument("--date", help="GSW精确观察日，YYYY-MM-DD；不自动前填")
    analysis.add_argument("--data-path", type=Path, default=Path("data/raw/gsw.csv"))
    fetch = sub.add_parser("fetch-gsw", help="下载官方拟合零息曲线到唯一原始文件")
    fetch.add_argument("--data-path", type=Path, default=Path("data/raw/gsw.csv"))
    args = parser.parse_args()
    try:
        if args.command == "fetch-gsw":
            print(json.dumps(fetch_gsw(args.data_path), ensure_ascii=False, indent=2))
            return
        config = load_config(args.config)
        if args.source == "gsw":
            if args.date is None:
                raise ValueError("--source gsw requires an exact --date YYYY-MM-DD")
            curve, provenance = load_gsw(args.data_path, args.date)
            report = analyze(config, curve, provenance)
        else:
            if args.date is not None:
                raise ValueError("--date is only valid with --source gsw")
            report = analyze(config)
        write_report(report, args.output)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"分析失败：{exc}\n")
    print(f"已写入 {args.output}；来源={report['provenance']['source']}，"
          f"价值={report['portfolio']['value']:,.2f} USD")


if __name__ == "__main__":
    main()
