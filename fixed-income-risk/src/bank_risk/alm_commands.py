"""ALM delivery commands, all computations using the existing durable runner."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .alm_inputs import (
    DEFAULT_STORE,
    FIXING_ENDPOINT,
    InputStore,
    bind_input,
    compare_alm_results,
    fetch_fr007_fixings,
    import_contracts,
    load_fr007_fixings,
    read_bound_input,
)
from .cashflows import exact_keys

CONFIGS = {"alm_study": "study.json", "alm_behavior_validation": "behavior_validation.json",
           "alm_fr007": "fr007_contract.json", "alm_benchmark": "benchmark.json",
           "alm_import": "book.json", "alm_quote_risk": "quote_risk.json", "alm_attribution": "quote_risk.json",
           "alm_deposit_controls": "deposit_controls.json", "alm_income_limit": "income_limit.json",
           "alm_rollforward": "rollforward.json", "alm_rolling_validation": "rolling_validation.json"}
QUOTE_TASKS = {"alm_quote_risk", "alm_attribution"}
STUDY_QUOTE_TASKS = {"alm_deposit_controls", "alm_income_limit"}
COMMANDS = {name.replace("_", "-"): name for name in CONFIGS}
COMMANDS.update({name: None for name in ("alm-inputs", "fetch-alm-fixings", "alm-compare", "alm-replay")})


def add_arguments(sub):
    for name, task in COMMANDS.items():
        command = sub.add_parser(name, help="ALM研究、输入复算与验证；结果复用规范任务库")
        command.add_argument("--db", type=Path, default=Path("reports/results.sqlite"))
        if task:
            command.set_defaults(task=task)
            command.add_argument("--config", type=Path)
            command.add_argument("--data-path", type=Path)
            command.add_argument("--input-sha", help="显式选择已留存的市场输入，缺省绑定当前输入")
            command.add_argument("--timeout", type=float, default=7200)
            command.add_argument("--run-tag", default="")
            if task == "alm_income_limit":
                command.add_argument("--max-nii-loss", type=float, help="全部设计压力情景下最大可接受经营收入损失（元）")
                command.add_argument("--gross-budget-cny", type=float, help="新增交易总绝对面值上限（元）")
                command.add_argument("--fee-budget-cny", type=float, help="一次性交易费用预算（元）")
            if task == "alm_import":
                command.add_argument("--asset-control", type=float, required=True)
                command.add_argument("--liability-control", type=float, required=True)
        elif name in ("alm-inputs", "fetch-alm-fixings"):
            command.add_argument("--data-path", type=Path, default=DEFAULT_STORE)
            if name == "fetch-alm-fixings":
                command.add_argument("--start-date", default="2026-11-16")
                command.add_argument("--end-date", default="2026-11-16")
        elif name == "alm-compare":
            command.add_argument("--job-ids", type=int, nargs="+", required=True)
        else:
            command.add_argument("--job-id", type=int, required=True)
            command.add_argument("--timeout", type=float, default=7200)
            command.add_argument("--run-tag", default="")


def _quote_payload(protocol, directory, input_sha):
    exact_keys(protocol, {"book_path", "swap_path", "product_groups"}, set(), "quote risk protocol")
    config = {"product_groups": protocol["product_groups"]}
    sources = []
    for key in ("book", "swap"):
        relative = protocol[key + "_path"]
        if not isinstance(relative, str) or not relative.strip():
            raise ValueError(f"{key}_path must name a config")
        path = directory / relative
        spec = json.loads(path.read_text(encoding="utf-8"))
        market = spec.get("market_data")
        if not isinstance(market, dict) or not isinstance(market.get("path"), str) or not market["path"]:
            raise ValueError(f"{key} requires a retained market_data path")
        sources.append((path.parent / market["path"]).resolve())
        config[key] = spec
    if sources[0] != sources[1]:
        raise ValueError("book and swap must use the same retained market input store")
    return {"config": config, "market_input": bind_input(sources[0], identity=input_sha),
            "fixing_input": bind_input(sources[0], kind="fr007_fixings")}


def prepare_payload(task, *, config_path=None, data_path=None, controls=None, input_sha=None):
    if task not in CONFIGS:
        raise ValueError("unknown ALM delivery task")
    if controls is not None and task != "alm_import":
        raise ValueError("principal controls apply only to alm-import")
    path = Path(config_path or Path("../asset-liability/configs") / CONFIGS[task]).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if task == "alm_rolling_validation":
        from .alm_rolling_validation import prepare_rolling_payload

        if data_path is not None or input_sha is not None:
            raise ValueError("rolling validation selects market inputs by cutoff from its protocol")
        payload = prepare_rolling_payload(config, path)
        validate_payload(task, payload)
        return payload
    if task in QUOTE_TASKS | STUDY_QUOTE_TASKS:
        if data_path is not None:
            raise ValueError("quote risk uses the market and fixing store declared by its inputs")
        settings = None
        if task in STUDY_QUOTE_TASKS:
            settings = dict(config)
            relative = settings.pop("quote_protocol", None)
            if not isinstance(relative, str) or not relative.strip():
                raise ValueError("study requires quote_protocol path")
            path = path.parent / relative
            config = json.loads(path.read_text(encoding="utf-8"))
        payload = _quote_payload(config, path.parent, input_sha)
        if settings is not None:
            payload["config"]["settings"] = settings
        validate_payload(task, payload)
        return payload
    payload = {"config": config}
    if "market_data" in config:
        market = config["market_data"]
        source = (path.parent / market["path"]).resolve()
        payload["market_input"] = bind_input(source, identity=input_sha)
    elif input_sha is not None:
        raise ValueError("--input-sha requires market_data")
    if task == "alm_import":
        if data_path is None or controls is None:
            raise ValueError("alm-import requires CSV and both original-principal controls")
        payload["config"], payload["import_audit"] = import_contracts(config, Path(data_path).read_bytes(), controls)
        payload["import_audit"]["source_path"] = str(Path(data_path).resolve())
    elif task == "alm_behavior_validation" and config.get("source", {}).get("kind") == "provided_csv":
        if data_path is None:
            raise ValueError("provided_csv requires --data-path")
        # Keep the actual external observation bytes as this task's input. The
        # operator's source is not overwritten or deleted.
        payload["observation_input"] = InputStore(DEFAULT_STORE).put(Path(data_path).read_bytes(), "behavior_csv")
    elif data_path is not None:
        raise ValueError("--data-path is only used for contract or observed behavior CSV")
    if task == "alm_fr007" and config.get("fixing_source", "").startswith(FIXING_ENDPOINT + "?"):
        store = payload.get("market_input", {}).get("data_path", str(DEFAULT_STORE.resolve()))
        payload["fixing_input"] = bind_input(store, kind="fr007_fixings")
    validate_payload(task, payload)
    return payload


def validate_payload(task, payload):
    if task not in CONFIGS or not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("ALM delivery requires a registered task and config object")
    config = payload["config"]
    expected = {"config"}
    if task == "alm_rolling_validation":
        exact_keys(config, {"book", "hedging", "market"}, set(), "bound rolling ALM protocol")
    if task in QUOTE_TASKS | STUDY_QUOTE_TASKS:
        expected_config = {"book", "swap", "product_groups"}
        if task in STUDY_QUOTE_TASKS:
            expected_config.add("settings")
        exact_keys(config, expected_config, set(), "quote risk inputs")
        if not all(isinstance(value, dict) for value in config.values()):
            raise ValueError("quote risk expects book, swap and product_groups objects")
        if not str(config["swap"].get("fixing_source", "")).startswith(FIXING_ENDPOINT + "?"):
            raise ValueError("quote risk requires a retained official FR007 fixing source")
        expected.update(("market_input", "fixing_input"))
    if "market_data" in config:
        expected.add("market_input")
    if task == "alm_import":
        expected.add("import_audit")
    if task == "alm_behavior_validation" and config.get("source", {}).get("kind") == "provided_csv":
        expected.add("observation_input")
    if task == "alm_fr007" and config.get("fixing_source", "").startswith(FIXING_ENDPOINT + "?"):
        expected.add("fixing_input")
    exact_keys(payload, expected, set(), "ALM delivery payload")
    for key in expected - {"config", "import_audit"}:
        item = payload[key]
        exact_keys(item, {"data_path", "sha256"}, set(), key)
        if (not isinstance(item["data_path"], str) or not item["data_path"]
                or not isinstance(item["sha256"], str) or len(item["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in item["sha256"])):
            raise ValueError(f"{key} requires path and SHA256")


def _verified_fixings(payload, config):
    fixing = load_fr007_fixings(read_bound_input(payload["fixing_input"], kind="fr007_fixings"))
    if fixing["url"] != config["fixing_source"]:
        raise ValueError("FR007 fixing source differs from the retained official request")
    for day, value in config["fixings"].items():
        if (day not in fixing["rates"]
                or not math.isclose(fixing["rates"][day], value, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("FR007 declared fixing conflicts with retained official input")
    return fixing


def execute(task, payload):
    validate_payload(task, payload)
    config, market = payload["config"], None
    if "market_input" in payload:
        from .alm_market import load_cny_market

        market = load_cny_market(read_bound_input(payload["market_input"]))
    if task in QUOTE_TASKS | STUDY_QUOTE_TASKS:
        from .alm_quote_risk import analyze_quote_risk

        fixing = _verified_fixings(payload, config["swap"])
        if task == "alm_income_limit":
            from .alm_income_limit import analyze_income_limit

            result = analyze_income_limit(config["book"], config["swap"], market,
                                          config["product_groups"], config["settings"])
        elif task == "alm_deposit_controls":
            from .alm_attribution import analyze_deposit_controls

            result = analyze_deposit_controls(config["book"], config["swap"], market,
                                              config["product_groups"], config["settings"])
        elif task == "alm_attribution":
            from .alm_attribution import analyze_attribution

            result = analyze_attribution(config["book"], config["swap"], market, config["product_groups"])
        else:
            result = analyze_quote_risk(config["book"], config["swap"], market, config["product_groups"])
        result["provenance"]["fixing_raw_sha256"] = fixing["sha256"]
        return result
    if task == "alm_rollforward":
        from .alm_rollforward import analyze_rollforward

        return analyze_rollforward(config)
    if task == "alm_rolling_validation":
        from .alm_rolling_validation import analyze_rolling_validation

        return analyze_rolling_validation(config)
    if task == "alm_study":
        from .alm_study import run_alm_study

        return run_alm_study(config, market)
    if task == "alm_benchmark":
        from .alm_benchmark import run_alm_benchmark

        return run_alm_benchmark(config)
    if task == "alm_behavior_validation":
        from .alm_calibration import analyze_behavior_validation

        raw = (read_bound_input(payload["observation_input"], kind="behavior_csv")
               if "observation_input" in payload else None)
        return analyze_behavior_validation(config, raw)
    if task == "alm_fr007":
        from .alm_fr007 import analyze_fr007

        fixing = None
        if "fixing_input" in payload:
            fixing = _verified_fixings(payload, config)
        result = analyze_fr007(config, market)
        if fixing:
            result["provenance"]["fixing_raw_sha256"] = fixing["sha256"]
        return result
    from .alm import analyze_alm

    result = analyze_alm(config, market=market)
    result["import_audit"] = payload["import_audit"]
    return result


def handle(args):
    from .jobs import JobStore
    from .operations import _summary, run_until_done

    if args.command == "alm-inputs":
        if not args.data_path.exists():
            raise ValueError("input store does not exist; fetch explicitly first")
        result = InputStore(args.data_path).inventory()
    elif args.command == "fetch-alm-fixings":
        result = fetch_fr007_fixings(args.data_path, args.start_date, args.end_date)
    else:
        store = JobStore(args.db)
        if args.command == "alm-compare":
            records = []
            for identifier in args.job_ids:
                if store.get(identifier)["task"] not in ("alm", "alm_import"):
                    raise ValueError("comparison accepts only saved ALM books")
                records.append((identifier, store.read_result(identifier)))
            result = compare_alm_results(records)
        else:
            if args.command == "alm-replay":
                old = store.get(args.job_id)
                task = old["task"]
                if task not in {"alm", *CONFIGS}:
                    raise ValueError("replay accepts only ALM tasks")
                with store.connect() as conn:
                    row = conn.execute("SELECT payload FROM inputs WHERE hash=?", (old["input_hash"],)).fetchone()
                if row is None:
                    raise ValueError("original task input is missing")
                payload = json.loads(row[0])
            else:
                task = args.task
                controls = ({"asset": args.asset_control, "liability": args.liability_control}
                            if task == "alm_import" else None)
                payload = prepare_payload(task, config_path=args.config, data_path=args.data_path,
                                          controls=controls, input_sha=args.input_sha)
                if task == "alm_income_limit":
                    for key in ("max_nii_loss", "gross_budget_cny", "fee_budget_cny"):
                        override = getattr(args, key)
                        if override is not None:
                            payload["config"]["settings"][key] = override
            job = store.submit(task, payload, run_tag=args.run_tag)
            job = run_until_done(store, job["id"], args.timeout)
            if job["status"] == "failed":
                raise RuntimeError(f"job {job['id']} failed: {job['error']}")
            result = _summary(job)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return True
