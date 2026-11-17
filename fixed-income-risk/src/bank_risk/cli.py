"""Command line entry point."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="固收组合风险研究")
    parser.add_argument("command", choices=["analyze"])
    parser.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    # PLACEHOLDER F0: wiring only; no valuation or invented numerical result.
    report = {"schema_version": 1, "status": "spine_only", "config": config,
              "limitations": ["F0入口验证，尚未计算估值或风险"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"已写入 {args.output}；status={report['status']}")


if __name__ == "__main__":
    main()
