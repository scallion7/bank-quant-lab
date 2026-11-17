"""Command line entry point."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from . import __version__
from .config import load_config
from .core import ZeroCurve
from .data import fetch_gsw, load_gsw
from .operations import add_arguments, handle
from .pipeline import (
    analyze,
    check_study_protocol,
    write_dated_report,
    write_report,
    write_research_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="固收组合风险研究")
    parser.add_argument("--version", action="version", version=f"bank-risk {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="只读离线演示：人工曲线、报价风险与模型假设，不写报告")
    demo.add_argument("--project-dir", type=Path, default=Path("."), help="包含configs的项目目录")
    demo.add_argument("--extended", action="store_true", help="额外只读演示跨日账簿及相邻ALM子项目")
    analysis = sub.add_parser("analyze", help="估值、风险和情景分析")
    analysis.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    analysis.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    analysis.add_argument("--source", choices=["synthetic", "gsw"], default="synthetic")
    analysis.add_argument("--date", help="GSW精确观察日，YYYY-MM-DD；不自动前填")
    analysis.add_argument("--data-path", type=Path, default=Path("data/raw/gsw.csv"))
    fetch = sub.add_parser("fetch-gsw", help="下载官方拟合零息曲线到唯一原始文件")
    fetch.add_argument("--data-path", type=Path, default=Path("data/raw/gsw.csv"))
    treasury = sub.add_parser("fetch-treasury", help="下载官方年度par报价到唯一原始XML")
    treasury.add_argument("--year", type=int, required=True)
    treasury.add_argument("--data-path", type=Path, default=Path("data/raw/treasury_par.xml"))
    research = sub.add_parser("research", help="运行冻结协议的保留历史情景研究及性能基准")
    research.add_argument("--protocol", type=Path, default=Path("configs/research.json"))
    research.add_argument("--data-path", type=Path, default=Path("data/raw/gsw.csv"))
    research.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    dated = sub.add_parser("dated", help="日期化固定息债：市场曲线、结算估值与受约束对冲")
    dated.add_argument("--config", type=Path, default=Path("configs/dated_bonds.json"))
    dated.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    dated.add_argument("--source", choices=["config", "treasury"], default="config")
    dated.add_argument("--date", help="Treasury精确观察日，同时作为日期化交易日")
    dated.add_argument("--treasury-path", type=Path, default=Path("data/raw/treasury_par.xml"))
    dated.add_argument("--quote-risk", action="store_true", help="重标定报价风险和短端假设分析，仅Treasury")
    add_arguments(sub)
    args = parser.parse_args()
    try:
        if handle(args):
            return
        if args.command == "demo":
            from .demo import run_demo

            result = run_demo(args.project_dir)
            if args.extended:
                from .demo import extended_demo

                result["extensions"] = extended_demo(args.project_dir)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return
        if args.command == "fetch-treasury":
            from .treasury import fetch_treasury

            print(json.dumps(fetch_treasury(args.year, args.data_path), ensure_ascii=False, indent=2))
            return
        if args.command == "dated":
            from .config import load_dated_config
            from .dated_pipeline import analyze_dated, analyze_treasury_dated

            config = load_dated_config(args.config)
            if args.quote_risk and args.source != "treasury":
                raise ValueError("--quote-risk requires --source treasury")
            if args.source == "treasury":
                if args.date is None:
                    raise ValueError("--source treasury requires an exact --date")
                section = analyze_treasury_dated(
                    config, args.date, args.treasury_path, include_quote_risk=args.quote_risk)
            else:
                if args.date is not None:
                    raise ValueError("--date is only valid with --source treasury")
                section = analyze_dated(config)
            write_dated_report(section, args.output)
            print(f"已更新 {args.output} 的日期化估值；结算日={section['settlement_date']}，"
                  f"结算全价金额={section['totals']['dirty_value']:,.2f} USD，"
                  f"应计利息={section['totals']['accrued_interest']:,.2f} USD")
            if args.quote_risk:
                quote = section["quote_analysis"]
                print(f"报价平移DV01={quote['totals']['quote_parallel_dv01']:,.2f} USD/bp；"
                      f"数值诊断={'通过' if quote['diagnostics_passed'] else '需检查'}")
            return
        if args.command == "fetch-gsw":
            print(json.dumps(fetch_gsw(args.data_path), ensure_ascii=False, indent=2))
            return
        if args.command == "research":
            from .research import run_research, validate_protocol

            protocol_raw = args.protocol.read_bytes()
            protocol = validate_protocol(json.loads(protocol_raw))
            if args.output.exists():
                previous = json.loads(args.output.read_text(encoding="utf-8"))
                if not isinstance(previous, dict):
                    raise ValueError("existing report must be a JSON object")
                check_study_protocol(previous, protocol["study_id"], hashlib.sha256(protocol_raw).hexdigest())
            study, benchmark = run_research(args.protocol, args.data_path)
            config = load_config(args.protocol.resolve().parent.parent / protocol["portfolio_config"])
            curve = ZeroCurve(study["anchor"]["tenors"], study["anchor"]["zero_rates"])
            snapshot = analyze(config, curve, {**study["provenance"], "observation_date": study["anchor"]["date"]})
            write_research_report(study, benchmark, args.output, snapshot)
            comparison = study["comparisons"]["covariance_vs_parallel"]
            print(f"已更新 {args.output} 的历史研究和基准；"
                  f"测试情景={study['coverage']['test']['retained_pairs']}，"
                  f"主比较RMS差={comparison['delta_rms']:.2f} USD，95%区间={comparison['ci95']}")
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
    except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(2, f"分析失败：{exc}\n")
    print(f"已写入 {args.output}；来源={report['provenance']['source']}，"
          f"价值={report['portfolio']['value']:,.2f} USD")


if __name__ == "__main__":
    main()
