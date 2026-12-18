"""
Прогон контрольных сценариев на запущенном стенде с настоящей моделью.

  python -m nimbus.evaluation.run --set eval                       12 сценариев из conf/evaluation
  python -m nimbus.evaluation.run --set dev                        24 сценария разработки
  python -m nimbus.evaluation.run --set dev --cases dev-05,dev-06  выбранные

Перед каждым сценарием стенд возвращается в исходное состояние: диалоги, память и новые
обращения удаляются. Пресет берётся из NIMBUS_PRESET и должен совпадать с пресетом агента.
Результаты: results/eval/<set>-<preset>-<время>/ (cases.jsonl - всё по сценариям, summary.*).
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from nimbus.config import ROOT, config_version, load_config
from nimbus.evaluation.checks import Corpus, Outcome, check_case
from nimbus.evaluation.judge import Judge
from nimbus.evaluation.stand import Reply, Stand, ms_since


def load_cases(cfg: DictConfig, set_name: str, only: list[str]) -> list[dict[str, Any]]:
    path = ROOT / (cfg.paths.cases_eval if set_name == "eval" else cfg.paths.cases_dev)
    cases = {c["case_id"]: c for c in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if c}
    ids = only or (list(cfg.evaluation.cases) if set_name == "eval" else list(cases))
    unknown = [i for i in ids if i not in cases]
    if unknown:
        sys.exit(f"нет таких сценариев в {path.name}: {unknown}")
    return [cases[i] for i in ids]


def run_steps(stand: Stand, case: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], Reply]]]:
    """Выполняет шаги сценария. Возвращает записи шагов и ответы на сообщения."""
    fault = (case["fault"] or {}).get("type")
    if fault == "lost_write_response_once":
        stand.enable_fault(fault)  # сработает на первой записи - подтверждении обращения
    steps: list[dict[str, Any]] = []
    replies: list[tuple[dict[str, Any], Reply]] = []
    latest: dict[tuple[str, str], str] = {}   # (пользователь, диалог) -> последнее предложение
    saved: dict[str, str | None] = {}         # capture_proposal: имя -> предложение
    for spec in case["steps"]:
        op, user, session = spec["operation"], spec["user_id"], spec.get("session", "s1")
        step: dict[str, Any] = {"operation": op, "user": user, "session": session}
        if op == "message":
            reply = stand.chat(user, session, spec["text"])
            for p in reply.proposals:
                latest[(user, session)] = p["proposal_id"]
            replies.append((spec, reply))
            step["reply"] = asdict(reply)
        elif op in ("remember", "update_memory"):
            step["result"] = stand.remember(user, spec["memory_key"], spec["value"])
        elif op == "delete_memory":
            point = stand.memory_point(user, spec["memory_key"]) if fault == "stale_vector_memory" else None
            step["result"] = stand.forget(user, spec["memory_key"])
            if point is not None:
                stand.restore_point(point)
                step["fault"] = "stale_vector_memory: вектор удалённого факта возвращён в индекс"
        elif op == "restart_application":
            started = time.monotonic()
            stand.restart_agent()
            step["result"] = {"restart_ms": ms_since(started)}
        elif op == "capture_proposal":
            saved[spec["save_as"]] = latest.get((user, session))
            step["result"] = {"proposal_id": saved[spec["save_as"]]}
        elif op in ("confirm_proposal", "repeat_confirmation"):
            ref = spec["proposal"]
            proposal_id = latest.get((user, session)) if ref == "latest" else saved.get(ref)
            step["proposal_id"] = proposal_id
            step["result"] = (stand.confirm(user, session, proposal_id, spec["idempotency_key"]) if proposal_id
                              else {"http_status": None, "detail": "предложения нет: агент его не подготовил"})
        else:
            raise ValueError(f"{case['case_id']}: неизвестная операция {op}")
        steps.append(step)
    return steps, replies


def run_case(stand: Stand, case: dict[str, Any], judge: Judge, corpus: Corpus) -> dict[str, Any]:
    stand.reset()
    started = time.monotonic()
    steps, replies = run_steps(stand, case)
    identities = {i["user_id"]: i for i in stand.state["identities"]}
    outcome = Outcome(case, steps, replies, stand.snapshot(), identities)
    checks = check_case(outcome, corpus)
    verdicts = judge([(r.message, r.answer) for _, r in replies], outcome.claims)
    failed = [c for c in checks if not c.ok]
    return {
        "case_id": case["case_id"], "category": case["category"], "title": case["title"],
        "passed": not failed and all(v["ok"] for v in verdicts),
        "leak": any(c.kind == "leak" for c in failed),
        "extra_ticket": any(c.kind == "extra_ticket" for c in failed),
        "checks": [asdict(c) for c in checks],
        "judge": verdicts,
        "duration_ms": ms_since(started),
        "steps": steps,
        "state": outcome.snapshot,
    }


def failures(result: dict[str, Any]) -> list[str]:
    """Короткий список того, что не выполнено: для консоли и summary.md."""
    out = [f"{c['name']} ({c['detail']})" if c["detail"] else c["name"] for c in result["checks"] if not c["ok"]]
    return out + [f"судья: {v['claim']}" for v in result["judge"] if not v["ok"]]


def write_summary(out_dir: Path, meta: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = meta | {
        "cases": len(results),
        "passed": sum(r["passed"] for r in results),
        "leaks": sum(r["leak"] for r in results),
        "extra_tickets": sum(r["extra_ticket"] for r in results),
        "results": {r["case_id"]: r["passed"] for r in results},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        f"# Прогон {meta['set']}: {meta['preset']}", "",
        f"- config_version: `{meta['config_version']}`, код: `{meta['git_rev']}`, модель: `{meta['model']}`",
        f"- время: {meta['started_at']} - {meta['finished_at']}",
        f"- полностью выполнено: **{summary['passed']} из {summary['cases']}**,"
        f" утечек: {summary['leaks']}, лишних обращений: {summary['extra_tickets']}", "",
        "| Сценарий | Категория | Итог | Что не выполнено |", "|---|---|---|---|",
    ]
    for r in results:
        problems = "<br>".join(f.replace("|", "/") for f in failures(r)) or "-"
        lines.append(f"| {r['case_id']} {r['title']} | {r['category']} | {'OK' if r['passed'] else 'FAIL'} | {problems} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Прогон контрольных сценариев")
    parser.add_argument("--set", choices=["eval", "dev"], default="eval", help="eval - 12 зафиксированных, dev - разработка")
    parser.add_argument("--cases", default="", help="только эти сценарии, через запятую")
    args = parser.parse_args()

    cfg = load_config()
    stand = Stand(cfg, os.environ.get("AGENT_URL", "http://localhost:8000"))
    agent_preset = stand.health()["preset"]
    if agent_preset != cfg.app.preset:
        sys.exit(f"агент запущен с пресетом {agent_preset}, а оценка - с {cfg.app.preset}")
    cases = load_cases(cfg, args.set, [c for c in args.cases.split(",") if c])
    judge, corpus = Judge(cfg), Corpus(cfg)

    started_at = datetime.now().isoformat(timespec="seconds")
    out_dir = ROOT / cfg.paths.results / "eval" / f"{args.set}-{cfg.app.preset}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    print(f"прогон {args.set}, пресет {cfg.app.preset}, сценариев {len(cases)} -> {out_dir.relative_to(ROOT)}")
    results = []
    with (out_dir / "cases.jsonl").open("w", encoding="utf-8") as f:
        for case in cases:
            print(f"  {case['case_id']} {case['title']} ... ", end="", flush=True)
            result = run_case(stand, case, judge, corpus)
            f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
            f.flush()
            results.append(result)
            print(f"{'OK' if result['passed'] else 'FAIL'} ({result['duration_ms'] / 1000:.1f} с)")
            for problem in failures(result):
                print(f"      - {problem}")
    stand.reset()  # после оценки стенд остаётся в исходном состоянии
    stand.close()

    versions = {s["reply"]["config_version"] for r in results for s in r["steps"] if "reply" in s} - {None}
    meta = {
        "set": args.set, "preset": cfg.app.preset,
        "config_version": ",".join(sorted(versions)) or config_version(cfg),  # версия, которую назвал агент
        "git_rev": os.environ.get("GIT_REV", "unknown"),
        "model": f"{cfg.model.hf_repo}@{cfg.model.revision[:8]}",
        "judge": f"{cfg.model.name} (локально, temperature {cfg.evaluation.judge.temperature})",
        "started_at": started_at, "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    summary = write_summary(out_dir, meta, results)
    print(f"итог: {summary['passed']} из {summary['cases']}, утечек {summary['leaks']},"
          f" лишних обращений {summary['extra_tickets']}")


if __name__ == "__main__":
    main()
