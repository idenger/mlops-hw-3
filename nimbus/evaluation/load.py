"""
Нагрузочный прогон (make load): одна смесь запросов при заданном параллелизме.

Сначала прогрев (в замеры не входит), затем измеряемые запросы. Каждый запрос - новый диалог,
действий с подтверждением в смеси нет. Замеры - у клиента: время до первого непустого текста
и до конца потока. Ошибка - любой запрос, который не завершился со статусом completed.
"""

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from typing import Any

from nimbus.config import ROOT, load_config
from nimbus.evaluation.stand import Reply, Stand


def run_batch(stand: Stand, mix: list[dict[str, str]], count: int, concurrency: int, tag: str) -> list[Reply]:
    """count запросов по кругу из смеси, одновременно выполняется не больше concurrency."""
    def one(i: int) -> Reply:
        q = mix[i % len(mix)]
        return stand.chat(q["user"], f"{tag}-{i}", q["message"], with_trace=False)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, range(count)))


def median(values: list[int | None]) -> int | None:
    clean = [v for v in values if v is not None]
    return round(statistics.median(clean)) if clean else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Нагрузочный прогон")
    parser.add_argument("--concurrency", type=int, default=1, help="сколько запросов одновременно")
    args = parser.parse_args()

    cfg = load_config()
    load = cfg.evaluation.load
    mix: list[dict[str, str]] = [{"user": q.user, "message": q.message} for q in load.mix]
    stand = Stand(cfg, os.environ.get("AGENT_URL", "http://localhost:8000"))
    agent_preset = stand.health()["preset"]
    if agent_preset != cfg.app.preset:
        sys.exit(f"агент запущен с пресетом {agent_preset}, а нагрузка - с {cfg.app.preset}")

    out_dir = ROOT / cfg.paths.results / "load" / f"{cfg.app.preset}-c{args.concurrency}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    print(f"нагрузка, пресет {cfg.app.preset}, параллелизм {args.concurrency} -> {out_dir.relative_to(ROOT)}")
    stand.reset()  # одинаковое исходное состояние: нет диалогов и памяти

    warmup = run_batch(stand, mix, load.warmup, args.concurrency, "warmup")
    started = time.monotonic()
    measured = run_batch(stand, mix, load.requests, args.concurrency, "load")
    wall_s = time.monotonic() - started
    stand.reset()  # после прогона стенд в исходном состоянии
    stand.close()

    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as f:  # исходные замеры по запросам
        for phase, replies in (("warmup", warmup), ("measured", measured)):
            for i, r in enumerate(replies):
                row = {"phase": phase, "i": i} | asdict(r) | {"answer_chars": len(r.answer)}
                row.pop("trace")
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ok = [r for r in measured if r.status == "completed"]
    errors = len(measured) - len(ok)
    versions = sorted({r.config_version for r in measured if r.config_version})
    summary: dict[str, Any] = {
        "preset": cfg.app.preset, "config_version": ",".join(versions),
        "git_rev": os.environ.get("GIT_REV", "unknown"),
        "model": f"{cfg.model.hf_repo}@{cfg.model.revision[:8]}",
        "concurrency": args.concurrency, "warmup": len(warmup), "requests": len(measured),
        "errors": errors, "error_rate": errors / len(measured),
        "median_ttft_ms": median([r.client_ttft_ms for r in ok]),      # медианы - по успешным запросам
        "median_duration_ms": median([r.client_duration_ms for r in ok]),
        "wall_s": round(wall_s, 1), "mix": mix,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"config_version {summary['config_version']}, код {summary['git_rev']}, за {summary['wall_s']} с")
    for r in measured:
        print(f"  {r.user:6s} {r.status or '-':10s} ttft {r.client_ttft_ms} мс, всего {r.client_duration_ms} мс  {r.message[:45]}")
    print("\n| Параллелизм | Запросов | Медиана до первого текста | Медиана полной длительности | Доля ошибок |")
    print("|---|---:|---:|---:|---:|")
    print(f"| {args.concurrency} | {len(measured)} | {summary['median_ttft_ms'] or '-'} мс "
          f"| {summary['median_duration_ms'] or '-'} мс | {summary['error_rate']:.0%} |")


if __name__ == "__main__":
    main()
