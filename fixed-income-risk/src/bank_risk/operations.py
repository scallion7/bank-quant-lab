"""CLI for the durable, local research execution path."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .jobs import TASKS, JobStore, digest, run_one

DEFAULT_CONFIGS = {
    "lifecycle": "configs/lifecycle.json",
    "alm": "../asset-liability/configs/book.json",
    "dated_benchmark": "configs/dated_benchmark.json",
    "dated_analysis": "configs/dated_bonds.json",
}


def add_arguments(sub):
    from .alm_commands import add_arguments as add_alm_arguments

    add_alm_arguments(sub)
    models = sub.add_parser("credit-models", help="按研究和用途查看、启用或回滚本地信用模型")
    model_actions = models.add_subparsers(dest="model_action", required=True)
    for action in ("list", "activate", "rollback"):
        command = model_actions.add_parser(action)
        _db_argument(command)
        command.add_argument("--study-id", default=None if action == "list" else "uci_credit_behavior_v1")
        command.add_argument("--purpose", default=None if action == "list" else "behavior_pd")
        if action != "list":
            command.add_argument("--model-job", type=int, required=True)
            command.add_argument("--reason", required=True)
            command.add_argument("--expected-generation", type=int)
    alm_fetch = sub.add_parser("fetch-alm-market", help="显式获取并校验CFETS LPR及FR007报价，写唯一原始输入")
    alm_fetch.add_argument("--data-path", type=Path, default=Path("../asset-liability/data/raw/inputs.sqlite"))
    alm_fetch.add_argument("--start-date", default="2026-11-10")
    alm_fetch.add_argument("--end-date", default="2026-11-16")
    alm_fetch.add_argument("--lpr-start-date", default="2025-01-01")
    fetch = sub.add_parser("fetch-auctions", help="下载并验证三次官方历史拍卖；只保存唯一原始文件")
    fetch.add_argument("--data-path", type=Path, default=Path("data/raw/treasury_auctions.json"))
    credit_fetch = sub.add_parser("fetch-credit", help="显式下载并校验UCI官方CSV，仅保存一个原始文件")
    credit_fetch.add_argument("--data-path", type=Path,
                              default=Path("../credit-risk/data/raw/uci_credit.csv"))
    for name, task in (("auctions", "auctions"), ("lifecycle", "lifecycle"),
                       ("alm", "alm"), ("dated-benchmark", "dated_benchmark"),
                       ("credit-audit", "credit_audit"), ("credit-train", "credit_train"),
                       ("credit-score", "credit_score"), ("credit-monitor", "credit_monitor"),
                       ("credit-temporal", "credit_temporal"),
                       ("credit-evaluate", "credit_evaluate"),
                       ("credit-stability", "credit_stability"),
                       ("credit-benchmark", "credit_benchmark")):
        command = sub.add_parser(name, help=f"同步运行{task}任务，结果只存SQLite")
        command.set_defaults(task=task)
        _input_arguments(command)
        command.add_argument("--timeout", type=float, default=1200)
    jobs = sub.add_parser("jobs", help="持久任务：提交、执行、监控与读取规范结果")
    actions = jobs.add_subparsers(dest="action", required=True)
    submit = actions.add_parser("submit")
    submit.add_argument("--task", choices=TASKS, required=True)
    _input_arguments(submit)
    worker = actions.add_parser("worker")
    _db_argument(worker)
    worker.add_argument("--drain", action="store_true", help="处理全部等待任务及有限退避，空队列后退出")
    worker.add_argument("--timeout", type=float, default=1200)
    worker.add_argument("--lease-seconds", type=float, default=60)
    status = actions.add_parser("status")
    _db_argument(status)
    status.add_argument("--job-id", type=int)
    status.add_argument("--result", action="store_true", help="stdout读取指定任务结果，不另存报告")
    health = actions.add_parser("health")
    _db_argument(health)


def _db_argument(command):
    command.add_argument("--db", type=Path, default=Path("reports/results.sqlite"))


def _input_arguments(command):
    _db_argument(command)
    command.add_argument("--config", type=Path)
    command.add_argument("--data-path", type=Path)
    command.add_argument("--input-sha", help="ALM选择已留存的市场输入")
    command.add_argument("--asset-control", type=float, help="ALM导入资产原始本金控制额")
    command.add_argument("--liability-control", type=float, help="ALM导入负债原始本金控制额")
    command.add_argument("--model-job", type=int, help="显式信用训练任务；缺省使用研究/用途的启用模型")
    command.add_argument("--study-id", help="信用启用模型所属研究，缺省uci_credit_behavior_v1")
    command.add_argument("--purpose", default="behavior_pd", help="启用模型用途")
    command.add_argument("--as-of", help="评分观察日或标签评价截止日，YYYY-MM-DD")
    command.add_argument("--score-job", type=int, help="延迟评价引用的成功评分任务")
    command.add_argument("--labels-path", type=Path, help="延迟标签CSV")
    command.add_argument("--label-kind", choices=("observed", "synthetic"), default="observed")
    command.add_argument("--artifact-dir", type=Path, help="训练工件规范目录，仅credit-train")
    command.add_argument("--scenario", choices=("base", "missing", "category", "shift"),
                         default="base", help="信用批次模拟压力；base不修改输入")
    command.add_argument("--idempotency-key")
    command.add_argument("--run-tag", default="", help="显式独立运行标识；默认相同输入复用已有任务")
    command.add_argument("--max-attempts", type=int, default=3)


def build_payload(task: str, *, config_path: Path | None = None,
                  data_path: Path | None = None, model_job_id: int | None = None,
                  scenario: str = "base", db_path: Path | None = None,
                  study_id: str | None = None, purpose: str = "behavior_pd",
                  as_of: str | None = None, score_job_id: int | None = None,
                  labels_path: Path | None = None, label_kind: str = "observed",
                  artifact_dir: Path | None = None, input_sha: str | None = None,
                  asset_control: float | None = None, liability_control: float | None = None) -> dict:
    if task.startswith("alm_"):
        from .alm_commands import prepare_payload as prepare_alm_payload

        controls = ({"asset": asset_control, "liability": liability_control}
                    if asset_control is not None or liability_control is not None else None)
        return prepare_alm_payload(task, config_path=config_path, data_path=data_path,
                                   controls=controls, input_sha=input_sha)
    if (asset_control is not None or liability_control is not None
            or input_sha is not None and task != "alm"):
        raise ValueError("input identity and principal controls apply only to ALM tasks")
    if task.startswith("credit_"):
        from .credit.commands import prepare_payload

        return prepare_payload(task, config_path=config_path, data_path=data_path,
                               model_job_id=model_job_id, scenario=scenario, db_path=db_path,
                               study_id=study_id, purpose=purpose, as_of=as_of,
                               score_job_id=score_job_id, labels_path=labels_path,
                               label_kind=label_kind, artifact_dir=artifact_dir)
    if (model_job_id is not None or scenario != "base" or study_id is not None
            or purpose != "behavior_pd" or as_of is not None or score_job_id is not None
            or labels_path is not None or label_kind != "observed" or artifact_dir is not None):
        raise ValueError("--model-job and --scenario apply only to credit scoring/monitoring")
    if task == "auctions":
        if config_path is not None:
            raise ValueError("auctions uses --data-path, not --config")
        source = (data_path or Path("data/raw/treasury_auctions.json")).resolve()
        return {"data_path": str(source), "sha256": digest(source.read_bytes())}
    if task not in DEFAULT_CONFIGS or data_path is not None:
        raise ValueError("synthetic tasks require a registered task and --config only")
    source_config = (config_path or Path(DEFAULT_CONFIGS[task])).resolve()
    config = json.loads(source_config.read_text(encoding="utf-8"))
    if task == "alm" and "market_data" in config:
        market = config["market_data"]
        if not isinstance(market, dict) or not isinstance(market.get("path"), str) or not market["path"].strip():
            raise ValueError("market_data.path must name the canonical raw input")
        source = (source_config.parent / market["path"]).resolve()
        from .alm_inputs import bind_input

        return {"config": config, "market_input": bind_input(source, identity=input_sha)}
    if input_sha is not None:
        raise ValueError("--input-sha requires market_data")
    return {"config": config}


def _summary(job):
    return {key: job[key] for key in ("id", "task", "status", "epoch", "error", "result_hash")}


def run_until_done(store: JobStore, job_id: int, timeout_seconds: float) -> dict:
    while True:
        job = store.get(job_id)
        if job["status"] in ("succeeded", "failed"):
            return job
        if job["status"] == "running":
            # Another worker owns this job. Do not relaunch or silently wait forever.
            raise RuntimeError(f"job {job_id} is already running; inspect jobs status")
        delay = max(0, job["available_at"] - time.time())
        if delay:
            time.sleep(min(delay, 1))
            continue
        run_one(store, job_id=job_id, timeout_seconds=timeout_seconds)


def handle(args) -> bool:
    from .alm_commands import COMMANDS
    from .alm_commands import handle as handle_alm

    if args.command in COMMANDS:
        return handle_alm(args)
    if args.command == "credit-models":
        from .credit.registry import activate_model, list_models

        if args.model_action == "list":
            result = list_models(args.db, study_id=args.study_id, purpose=args.purpose)
        else:
            result = activate_model(JobStore(args.db), args.study_id, args.purpose,
                                    args.model_job, args.reason,
                                    expected_generation=args.expected_generation,
                                    action="rollback" if args.model_action == "rollback" else "activate")
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return True
    if args.command == "fetch-alm-market":
        from .alm_market import fetch_cny_market

        print(json.dumps(fetch_cny_market(args.data_path, args.start_date, args.end_date,
                                          lpr_start_date=args.lpr_start_date), ensure_ascii=False, indent=2))
        return True
    if args.command == "fetch-credit":
        from .credit.data import fetch_credit

        print(json.dumps(fetch_credit(args.data_path), ensure_ascii=False, indent=2))
        return True
    if args.command == "fetch-auctions":
        from .auctions import fetch_auctions

        print(json.dumps(fetch_auctions(args.data_path), ensure_ascii=False, indent=2))
        return True
    if args.command not in ("auctions", "lifecycle", "alm", "dated-benchmark", "jobs",
                            "credit-audit", "credit-train", "credit-score",
                            "credit-monitor", "credit-temporal", "credit-evaluate",
                            "credit-stability", "credit-benchmark"):
        return False
    store = JobStore(args.db)
    if args.command != "jobs" or args.action == "submit":
        payload = build_payload(args.task, config_path=args.config, data_path=args.data_path,
                                model_job_id=args.model_job, scenario=args.scenario, db_path=args.db,
                                study_id=args.study_id, purpose=args.purpose, as_of=args.as_of,
                                score_job_id=args.score_job, labels_path=args.labels_path,
                                label_kind=args.label_kind, artifact_dir=args.artifact_dir,
                                input_sha=args.input_sha, asset_control=args.asset_control,
                                liability_control=args.liability_control)
        job = store.submit(args.task, payload, idempotency_key=args.idempotency_key,
                           max_attempts=args.max_attempts, run_tag=args.run_tag)
        if args.command != "jobs":
            job = run_until_done(store, job["id"], args.timeout)
        print(json.dumps(_summary(job), ensure_ascii=False, indent=2))
        if job["status"] == "failed":
            raise RuntimeError(f"job {job['id']} failed: {job['error']}")
    elif args.action == "health":
        print(json.dumps(store.health(), ensure_ascii=False, indent=2))
    elif args.action == "status":
        if args.result and args.job_id is None:
            raise ValueError("--result requires --job-id")
        value = (store.read_result(args.job_id) if args.result else store.get(args.job_id)
                 ) if args.job_id is not None else store.list_jobs()
        print(json.dumps(value, ensure_ascii=False, indent=2))
    else:
        while True:
            job = run_one(store, lease_seconds=args.lease_seconds, timeout_seconds=args.timeout)
            if job is not None:
                print(json.dumps(_summary(job), ensure_ascii=False), flush=True)
            if not args.drain:
                break
            if job is None:
                waiting = [j for j in store.list_jobs(10000) if j["status"] in ("queued", "retry_wait")]
                if not waiting:
                    break
                time.sleep(min(1, max(0.05, min(j["available_at"] for j in waiting) - time.time())))
    return True
