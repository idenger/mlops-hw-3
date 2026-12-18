"""Контракт API агента и надёжность: SSE, повтор по ключу, 409, лимиты, сбой модели,
таймаут, отмена при уходе клиента, трасса без секретов."""
import asyncio
import json
import uuid

import pytest

from nimbus.agent import store
from nimbus.agent.engine import Event
from nimbus.agent.llm import ToolCall
from nimbus.agent.service import AgentService
from nimbus.config import load_config


def call(name: str, args: dict, i: int = 0) -> ToolCall:
    return ToolCall(f"c{i}", name, json.dumps(args))


def sse_events(text: str) -> list[tuple[str, dict]]:
    """Разбор ответа SSE: [(тип события, данные)]."""
    events, kind = [], "message"
    for line in text.splitlines():
        if line.startswith("event:"):
            kind = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            events.append((kind, json.loads(line.removeprefix("data:"))))
    return events


async def collect(service: AgentService, user: str, session: str, message: str = "вопрос",
                  key: str | None = None) -> list[Event]:
    return [e async for e in service.chat(user, session, message, key or str(uuid.uuid4()))]


def history_size(db, session: str) -> int:
    row = db.execute("SELECT count(*) FROM messages m JOIN dialogs d USING (dialog_id) WHERE d.session = %s",
                     (session,)).fetchone()
    return row[0]


async def test_sse_contract_and_trace(make_service, api, auth, db, secrets):
    service, _ = make_service([[call("get_account", {})], ["Лимит Team - 1024 МиБ ", "[upload_limits v2]."]])
    r = await api(service).post("/chat", json={"session": "s1", "message": "Можно загрузить файл 800 МиБ на Team?"},
                                headers=auth("alice", "key-1"))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "start" and kinds[-1] == "finish" and "tool" in kinds and "text" in kinds
    request_id = events[0][1]["request_id"]
    assert r.headers["x-request-id"] == request_id
    finish = events[-1][1]
    assert finish["status"] == "completed" and finish["sources"] == [{"document_id": "upload_limits", "version": 2}]
    assert finish["ttft_ms"] is not None and finish["duration_ms"] >= finish["ttft_ms"]

    state = (await api(service).get(f"/requests/{request_id}", headers=auth("alice"))).json()
    assert state["request"]["status"] == "completed"
    assert state["request"]["config_version"] == events[0][1]["config_version"]  # версия в итоге запроса
    stages = [t["stage"] for t in state["trace"]]
    assert stages == ["memory", "retrieval", "context", "llm", "tool", "llm", "final"]
    dumped = json.dumps(state, ensure_ascii=False)
    assert not any(s in dumped for s in secrets)
    assert history_size(db, "s1") == 2


async def test_same_key_replays_stored_result(make_service, api, auth):
    service, llm = make_service([["Ответ один раз."]])
    client = api(service)
    body = {"session": "s1", "message": "Какой лимит?"}
    first = sse_events((await client.post("/chat", json=body, headers=auth("alice", "key-1"))).text)
    again = sse_events((await client.post("/chat", json=body, headers=auth("alice", "key-1"))).text)
    assert len(llm.seen) == 1  # модель не вызывалась повторно
    assert again[0][1]["replay"] is True and again[0][1]["request_id"] == first[0][1]["request_id"]
    assert "".join(d["delta"] for k, d in again if k == "text") == "Ответ один раз."

    other = await client.post("/chat", json=body | {"message": "Другой текст"}, headers=auth("alice", "key-1"))
    assert other.status_code == 409


async def test_second_request_in_same_dialog_conflicts(make_service, api, auth):
    service, _ = make_service([["долго "] * 20], delay=0.05)
    running = service.chat("alice", "busy", "первый", str(uuid.uuid4()))
    await anext(running)  # первый запрос начат и выполняется
    with pytest.raises(store.Conflict) as e:
        await anext(service.chat("alice", "busy", "второй", str(uuid.uuid4())))
    assert e.value.reason == "busy"
    r = await api(service).post("/chat", json={"session": "busy", "message": "третий"}, headers=auth("alice", "k3"))
    assert r.status_code == 409
    other, _ = make_service([["другой диалог"]])
    assert (await collect(other, "alice", "busy-2"))[-1].data["status"] == "completed"  # другие диалоги работают
    async for _ in running:
        pass


@pytest.mark.parametrize("steps, reason", [
    ([[call("get_ticket", {"ticket_id": "T100"}, i)] for i in range(5)], "max_same_call"),
    ([[call("get_ticket", {"ticket_id": f"T{100 + i}"}, i)] for i in range(10)], "max_steps"),
    ([[call("get_ticket", {"ticket_id": f"T{100 + i}"}, i) for i in range(10)]], "max_tool_calls"),
])
async def test_limits_end_with_explained_status(make_service, db, steps, reason):
    service, _ = make_service(steps)
    finish = (await collect(service, "alice", f"lim-{reason}"))[-1].data
    assert finish["status"] == "limit_exceeded" and finish["error"].startswith(reason)
    assert history_size(db, f"lim-{reason}") == 0  # незавершённый ответ не попадает в историю


async def test_invalid_tool_arguments_are_controlled(make_service):
    service, llm = make_service([[call("get_ticket", {"ticket_id": "../etc"})], ["Номер обращения неверный."]])
    events = await collect(service, "alice", "s1")
    tool = next(e.data for e in events if e.type == "tool")
    assert tool["error"] == "invalid_arguments" and events[-1].data["status"] == "completed"
    assert '"invalid_arguments"' in llm.seen[1][-1]["content"]  # модель получила понятную ошибку


async def test_unknown_tool_is_controlled(make_service):
    service, llm = make_service([[call("run_sql", {"query": "SELECT 1"})], ["Такой операции нет."]])
    events = await collect(service, "alice", "s1")
    tool = next(e.data for e in events if e.type == "tool")
    assert tool["error"] == "unknown_tool" and events[-1].data["status"] == "completed"
    assert '"unknown_tool"' in llm.seen[1][-1]["content"]  # модель получила понятную ошибку


async def test_dialog_history_survives_restart(make_service):
    before, _ = make_service([["Лимит Team - 1024 МиБ."]])
    await collect(before, "alice", "s1", "Какой лимит загрузки на Team?")
    after, llm = make_service([["Тот же лимит."]])  # "перезапуск": новые объекты сервиса, та же БД
    await collect(after, "alice", "s1", "А для Business?")
    history = [(m["role"], m["content"]) for m in llm.seen[0][1:-1]]  # между system и новым вопросом
    assert history == [("user", "Какой лимит загрузки на Team?"), ("assistant", "Лимит Team - 1024 МиБ.")]


async def test_llm_unavailable(make_service, db):
    service, _ = make_service(fail=True)
    finish = (await collect(service, "alice", "s1"))[-1].data
    assert finish["status"] == "failed" and finish["error"].startswith("llm_unavailable")
    assert finish["ttft_ms"] is None and history_size(db, "s1") == 0


async def test_timeout_keeps_partial_answer(make_service, db):
    fast = load_config(overrides=["agent.request_timeout_s=1"])
    service, _ = make_service([["слово "] * 50], delay=0.1, config=fast)
    events = await collect(service, "alice", "slow")
    assert events[-1].data["status"] == "timeout"
    answer = db.execute("SELECT status, answer FROM agent_requests").fetchone()
    assert answer[0] == "timeout" and answer[1].startswith("слово")
    assert history_size(db, "slow") == 0


async def test_client_disconnect_cancels_request(make_service, db):
    service, _ = make_service([["слово "] * 100], delay=0.05)
    stream = service.chat("alice", "s1", "вопрос", str(uuid.uuid4()))
    request_id = (await anext(stream)).data["request_id"]
    while (await anext(stream)).type != "text":
        pass
    await stream.aclose()  # клиент закрыл соединение
    await asyncio.wait(list(service.tasks))
    status, answer = db.execute("SELECT status, answer FROM agent_requests WHERE request_id = %s",
                                (uuid.UUID(request_id),)).fetchone()
    assert status == "cancelled" and len(answer) < len("слово ") * 100


async def test_stale_running_requests_fail_on_start(pool, db):
    """Запрос, оставшийся running после падения агента, при старте получает failed и не держит диалог."""
    dialog_id = await store.get_dialog(pool, "alice", "s1")
    await store.start_request(pool, kind="chat", dialog_id=dialog_id, user_id="alice", idempotency_key="k",
                              message="вопрос", preset="baseline", config_version="v")
    assert await store.fail_stale_requests(pool) == 1
    status, error = db.execute("SELECT status, error FROM agent_requests").fetchone()
    assert status == "failed" and error.startswith("interrupted")
