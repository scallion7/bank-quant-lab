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
    fetch = sub.add_parser("fetch-auctions", help="下载并验证三次官方历史拍卖；只保存唯一原始文件")
    fetch.add_argument("--data-path", type=Path, default=Path("data/raw/treasury_auctions.json"))
    for name, task in (("auctions", "auctions"), ("lifecycle", "lifecycle"),
                       ("alm", "alm"), ("dated-benchmark", "dated_benchmark")):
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
    command.add_argument("--idempotency-key")
    command.add_argument("--run-tag", default="", help="显式独立运行标识；默认相同输入复用已有任务")
    command.add_argument("--max-attempts", type=int, default=3)


def build_payload(task: str, *, config_path: Path | None = None,
                  data_path: Path | None = None) -> dict:
    if task == "auctions":
        if config_path is not None:
            raise ValueError("auctions uses --data-path, not --config")
        source = (data_path or Path("data/raw/treasury_auctions.json")).resolve()
        return {"data_path": str(source), "sha256": digest(source.read_bytes())}
    if task not in DEFAULT_CONFIGS or data_path is not None:
        raise ValueError("synthetic tasks require a registered task and --config only")
    config = json.loads((config_path or Path(DEFAULT_CONFIGS[task])).read_text(encoding="utf-8"))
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
    if args.command == "fetch-auctions":
        from .auctions import fetch_auctions

        print(json.dumps(fetch_auctions(args.data_path), ensure_ascii=False, indent=2))
        return True
    if args.command not in ("auctions", "lifecycle", "alm", "dated-benchmark", "jobs"):
        return False
    store = JobStore(args.db)
    if args.command != "jobs" or args.action == "submit":
        payload = build_payload(args.task, config_path=args.config, data_path=args.data_path)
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
