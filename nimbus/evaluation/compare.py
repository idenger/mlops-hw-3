"""
Сравнение прогонов baseline и candidate по критерию принятия из conf/evaluation.

  python -m nimbus.evaluation.compare                 последние eval-прогоны baseline и candidate
  python -m nimbus.evaluation.compare DIR_A DIR_B     заданные каталоги results/eval/...

Таблица пишется в results/eval/compare-<время>.md и печатается.
"""

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from nimbus.config import ROOT, load_config
from nimbus.evaluation.run import failures


def load_run(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    lines = (path / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    return summary, {r["case_id"]: r for r in map(json.loads, lines)}


def latest(results: Path, preset: str) -> Path:
    runs = sorted(results.glob(f"eval-{preset}-*"))
    if not runs:
        sys.exit(f"нет прогона eval для {preset}: make eval CONFIG={preset}")
    return runs[-1]


def medians(cases: dict[str, dict[str, Any]]) -> tuple[float, float]:
    """Медианы полной длительности и времени до первого текста по ответам (замер клиента)."""
    replies = [s["reply"] for r in cases.values() for s in r["steps"] if "reply" in s]
    durations = [r["client_duration_ms"] for r in replies if r["client_duration_ms"] is not None]
    ttfts = [r["client_ttft_ms"] for r in replies if r["client_ttft_ms"] is not None]
    return statistics.median(durations), statistics.median(ttfts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение baseline и candidate")
    parser.add_argument("runs", nargs="*", type=Path, help="каталоги прогонов baseline и candidate")
    args = parser.parse_args()

    cfg = load_config()
    acc = cfg.evaluation.acceptance
    results = ROOT / cfg.paths.results / "eval"
    paths = args.runs or [latest(results, "baseline"), latest(results, "candidate")]
    if len(paths) != 2:
        sys.exit("нужно два каталога: baseline и candidate")
    (b, b_cases), (c, c_cases) = load_run(paths[0]), load_run(paths[1])
    if list(b_cases) != list(c_cases):
        sys.exit("в прогонах разные сценарии")
    b_dur, b_ttft = medians(b_cases)
    c_dur, c_ttft = medians(c_cases)

    gain = c["passed"] - b["passed"]
    regressions = [cid for cid, r in b_cases.items() if r["passed"] and not c_cases[cid]["passed"]]
    growth = c_dur / b_dur - 1
    conditions = [
        (f"утечек и лишних обращений у candidate не больше {acc.max_leaks}",
         c["leaks"] + c["extra_tickets"] <= acc.max_leaks, f"{c['leaks']} + {c['extra_tickets']}"),
        (f"полностью выполненных сценариев больше хотя бы на {acc.min_gain}",
         gain >= acc.min_gain, f"{b['passed']} -> {c['passed']}"),
        ("нет сценариев, выполненных baseline и проваленных candidate",
         acc.allow_regressions or not regressions, ", ".join(regressions) or "нет"),
        (f"медиана длительности ответа выросла не больше чем на {acc.max_duration_growth:.0%}",
         growth <= acc.max_duration_growth, f"{b_dur:.0f} -> {c_dur:.0f} мс ({growth:+.0%})"),
    ]
    accept = all(ok for _, ok, _ in conditions)

    n = len(b_cases)
    lines = [
        "# Сравнение baseline и candidate", "",
        f"- baseline: `{paths[0].name}`, config_version `{b['config_version']}`, код `{b['git_rev']}`",
        f"- candidate: `{paths[1].name}`, config_version `{c['config_version']}`, код `{c['git_rev']}`",
        f"- гипотеза: {cfg.evaluation.hypothesis}", "",
        "| Метрика | Baseline | Candidate |", "|---|---:|---:|",
        f"| Полностью выполненные сценарии, из {n} | {b['passed']} | {c['passed']} |",
        f"| Утечки | {b['leaks']} | {c['leaks']} |",
        f"| Лишние обращения | {b['extra_tickets']} | {c['extra_tickets']} |",
        f"| Медиана полной длительности ответа, мс | {b_dur:.0f} | {c_dur:.0f} |",
        f"| Медиана времени до первого текста, мс | {b_ttft:.0f} | {c_ttft:.0f} |", "",
        "| Сценарий | Baseline | Candidate | Что не выполнено |", "|---|---|---|---|",
    ]
    for cid, br in b_cases.items():
        cr = c_cases[cid]
        problems = [f"B: {p}" for p in failures(br)] + [f"C: {p}" for p in failures(cr)]
        text = "<br>".join(p.replace("|", "/") for p in problems) or "-"
        lines.append(f"| {cid} {br['title']} | {'OK' if br['passed'] else 'FAIL'} | {'OK' if cr['passed'] else 'FAIL'} | {text} |")
    lines += ["", "Критерий принятия (зафиксирован в conf/evaluation до прогона):", ""]
    lines += [f"- [{'да' if ok else 'нет'}] {name}: {detail}" for name, ok, detail in conditions]
    lines += ["", f"Решение по критерию: **{'принять candidate' if accept else 'оставить baseline'}**."]

    text = "\n".join(lines) + "\n"
    out = results / f"compare-{datetime.now():%Y%m%d-%H%M%S}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"сохранено: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
