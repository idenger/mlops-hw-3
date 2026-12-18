"""Отладка агента без HTTP API: вопрос от имени пользователя, события - в консоль.

Запуск в контейнере agent: python -m nimbus.agent.debug --user alice "вопрос"  (make ask)
Пользователь задаётся напрямую: это инструмент разработчика внутри контейнера.
Клиенты работают через API агента с Bearer-токеном.
"""

import argparse
import asyncio
import json
import uuid

from nimbus.agent.service import AgentService
from nimbus.config import load_config
from nimbus.storage.db import make_pool


async def ask(user: str, session: str, question: str) -> None:
    cfg = load_config()
    pool = make_pool(cfg.infra.database_url)
    await pool.open()
    service = AgentService.create(cfg, pool)
    try:
        async for ev in service.chat(user, session, question, idempotency_key=f"debug-{uuid.uuid4()}"):
            d = ev.data
            if ev.type == "text":
                print(d["delta"], end="", flush=True)
            elif ev.type == "start":
                print(f"[start] request_id={d['request_id']} preset={d['preset']} config={d['config_version']}")
            elif ev.type == "tool":
                print(f"\n[tool] {d['name']}({d['arguments']}) -> {'ok' if d['ok'] else d['error']}")
            elif ev.type == "proposal":
                print(f"\n[proposal] {d['proposal_id']}: {json.dumps(d['ticket'], ensure_ascii=False)}")
            elif ev.type == "finish":
                print(f"\n[finish] status={d['status']} error={d['error']} sources={d['sources']}"
                      f" steps={d['steps']} tools={d['tool_calls']} ttft_ms={d['ttft_ms']} duration_ms={d['duration_ms']}")
    finally:
        await service.close()
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Вопрос агенту без HTTP API (отладка)")
    parser.add_argument("question")
    parser.add_argument("--user", default="alice")
    parser.add_argument("--session", default="debug")
    args = parser.parse_args()
    asyncio.run(ask(args.user, args.session, args.question))


if __name__ == "__main__":
    main()
