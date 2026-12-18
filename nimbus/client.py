"""
CLI-клиент агента NimbusDesk (HTTP API + SSE).

  python -m nimbus.client chat demo "Какой у нас тариф?" [--key K]   сообщение в диалог demo
  python -m nimbus.client confirm demo <proposal_id> --key K         подтвердить предложение
  python -m nimbus.client request <request_id>                       состояние и трасса запроса

  python -m nimbus.client remember client_os "Linux"                 сохранить или изменить факт памяти
  python -m nimbus.client forget client_os                           удалить факт
  python -m nimbus.client memory                                     свои факты

Пользователь: --user alice (токен из переменной TOKEN_ALICE) или --token. Адрес: --url или AGENT_URL.
Код выхода 0 - успех (completed, обращение создано), иначе 1.
"""

import argparse
import json
import os
import sys
import uuid
from collections.abc import Iterator

import httpx


def read_sse(response: httpx.Response) -> Iterator[tuple[str, dict]]:
    """Разбор потока SSE: пары (тип события, данные)."""
    event, data = "message", []
    for line in response.iter_lines():
        if line.startswith("event:"):
            event = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data.append(line.removeprefix("data:").strip())
        elif not line and data:  # пустая строка закрывает событие
            yield event, json.loads("\n".join(data))
            event, data = "message", []


def chat(client: httpx.Client, args: argparse.Namespace) -> int:
    key = args.key or str(uuid.uuid4())
    body = {"session": args.session, "message": args.message}
    with client.stream("POST", "/chat", json=body, headers={"Idempotency-Key": key}) as r:
        if r.status_code != 200:
            r.read()
            print(f"HTTP {r.status_code}: {r.json().get('detail')}")
            return 1
        status = None
        for event, d in read_sse(r):
            if event == "text":
                print(d["delta"], end="", flush=True)
            elif event == "start":
                replay = " (повтор сохранённого ответа)" if d.get("replay") else ""
                print(f"[start] request_id={d['request_id']} preset={d['preset']}{replay}")
            elif event == "tool":
                print(f"\n[tool] {d['name']}({d['arguments']}) -> {'ok' if d['ok'] else d['error']}")
            elif event == "proposal":
                print(f"\n[proposal] {d['proposal_id']} {json.dumps(d['ticket'], ensure_ascii=False)}"
                      f"\n  подтвердить: python -m nimbus.client --user {args.user} confirm {args.session}"
                      f" {d['proposal_id']} --key <ключ>")
            elif event == "finish":
                status = d["status"]
                print(f"\n[finish] status={status} error={d['error']} sources={d['sources']}"
                      f" ttft_ms={d['ttft_ms']} duration_ms={d['duration_ms']}")
    return 0 if status == "completed" else 1


def show(r: httpx.Response, ok: tuple[int, ...] = (200,)) -> int:
    """Код ответа и JSON; код выхода 0, если статус из ok."""
    print(f"HTTP {r.status_code}")
    print(json.dumps(r.json(), ensure_ascii=False, indent=2))
    return 0 if r.status_code in ok else 1


def confirm(client: httpx.Client, args: argparse.Namespace) -> int:
    key = args.key or str(uuid.uuid4())
    return show(client.post(f"/proposals/{args.proposal_id}/confirm", json={"session": args.session}, headers={"Idempotency-Key": key}), ok=(200, 201))


def request(client: httpx.Client, args: argparse.Namespace) -> int:
    return show(client.get(f"/requests/{args.request_id}"))


def remember(client: httpx.Client, args: argparse.Namespace) -> int:
    return show(client.put(f"/memory/{args.memory_key}", json={"value": args.value}))


def forget(client: httpx.Client, args: argparse.Namespace) -> int:
    return show(client.delete(f"/memory/{args.memory_key}"))


def memory(client: httpx.Client, args: argparse.Namespace) -> int:
    return show(client.get("/memory"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Клиент агента NimbusDesk")
    parser.add_argument("--user", default=os.environ.get("NIMBUS_USER", "alice"))
    parser.add_argument("--token", help="Bearer-токен (по умолчанию TOKEN_<USER> из окружения)")
    parser.add_argument("--url", default=os.environ.get("AGENT_URL", "http://localhost:8000"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("chat", help="сообщение агенту")
    p.add_argument("session")
    p.add_argument("message")
    p.add_argument("--key", help="Idempotency-Key (по умолчанию новый)")
    p = sub.add_parser("confirm", help="подтвердить предложение обращения")
    p.add_argument("session")
    p.add_argument("proposal_id")
    p.add_argument("--key", help="Idempotency-Key попытки (по умолчанию новый)")
    p = sub.add_parser("request", help="состояние и трасса запроса")
    p.add_argument("request_id")

    p = sub.add_parser("remember", help="сохранить или изменить факт памяти")
    p.add_argument("memory_key", metavar="KEY", help="ключ, например client_os")
    p.add_argument("value")
    p = sub.add_parser("forget", help="удалить факт памяти")
    p.add_argument("memory_key", metavar="KEY")
    sub.add_parser("memory", help="свои факты памяти")

    args = parser.parse_args()

    token = args.token or os.environ.get(f"TOKEN_{args.user.upper()}")
    if not token:
        sys.exit(f"нет токена: задайте --token или переменную TOKEN_{args.user.upper()}")
    timeout = httpx.Timeout(10, read=300)  # ответ агента приходит потоком, ждать его можно долго
    with httpx.Client(base_url=args.url, headers={"Authorization": f"Bearer {token}"}, timeout=timeout) as client:
        handler = {"chat": chat, "confirm": confirm, "request": request, "remember": remember, "forget": forget, "memory": memory}[args.command]
        try:
            code = handler(client, args) # выбор обработчика по команде и запуск
        except KeyboardInterrupt:  # обрыв соединения: агент сам остановит обработку (cancelled)
            sys.exit("\n[прервано]")
        except httpx.HTTPError as e:
            sys.exit(f"\nагент недоступен ({args.url}): {type(e).__name__}")
    sys.exit(code)


if __name__ == "__main__":
    main()
