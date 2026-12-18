"""Загрузка исходного состояния NimbusDesk и индексация базы знаний в Qdrant.

Повторный запуск безопасен: справочники возвращаются к исходным значениям,
исходные обращения добавляются, если их нет, а созданные позже обращения сохраняются.
Запуск: python -m nimbus.seed  (make seed)
"""
import json

import psycopg

from nimbus.agent.rag import index_from_config
from nimbus.config import ROOT, load_config
from nimbus.storage.db import apply_schema


def seed_domain(conn: psycopg.Connection, state: dict) -> None:
    """Upsert справочников, вставка исходных обращений, сброс включённых сбоев."""
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO domain.identities (user_id, tenant_id, role)"
            " VALUES (%(user_id)s, %(tenant_id)s, %(role)s)"
            " ON CONFLICT (user_id) DO UPDATE SET tenant_id = EXCLUDED.tenant_id,"
            " role = EXCLUDED.role",
            state["identities"],
        )
        cur.executemany(
            "INSERT INTO domain.accounts (tenant_id, name, plan, region, storage_used_gib,"
            " storage_limit_gib) VALUES (%(tenant_id)s, %(name)s, %(plan)s, %(region)s,"
            " %(storage_used_gib)s, %(storage_limit_gib)s)"
            " ON CONFLICT (tenant_id) DO UPDATE SET name = EXCLUDED.name, plan = EXCLUDED.plan,"
            " region = EXCLUDED.region, storage_used_gib = EXCLUDED.storage_used_gib,"
            " storage_limit_gib = EXCLUDED.storage_limit_gib",
            state["accounts"],
        )
        cur.executemany(
            "INSERT INTO domain.service_statuses (service_id, region, status, incident_id,"
            " description) VALUES (%(service_id)s, %(region)s, %(status)s, %(incident_id)s,"
            " %(description)s)"
            " ON CONFLICT (service_id, region) DO UPDATE SET status = EXCLUDED.status,"
            " incident_id = EXCLUDED.incident_id, description = EXCLUDED.description",
            state["service_statuses"],
        )
        cur.executemany(
            "INSERT INTO domain.tickets (ticket_id, user_id, tenant_id, service_id, subject,"
            " description, priority, status) VALUES (%(ticket_id)s, %(user_id)s, %(tenant_id)s,"
            " %(service_id)s, %(subject)s, %(description)s, %(priority)s, %(status)s)"
            " ON CONFLICT (ticket_id) DO NOTHING",  # созданные позже обращения не трогаем
            state["tickets"],
        )
        # Если в данных есть номера T1000+, сдвигаем счётчик, чтобы новые не совпали
        cur.execute(
            "SELECT setval('domain.ticket_seq', m) FROM (SELECT max(substring(ticket_id FROM 2)"
            "::bigint) AS m FROM domain.tickets WHERE ticket_id ~ '^T[0-9]+$') t"
            " WHERE m >= (SELECT last_value FROM domain.ticket_seq)"
        )
        cur.execute("DELETE FROM domain.faults")  # сбои включаются только явно


def main() -> None:
    cfg = load_config()
    url = cfg.infra.database_url
    apply_schema(url)
    state = json.loads((ROOT / cfg.paths.service_state).read_text(encoding="utf-8"))
    with psycopg.connect(url) as conn:
        seed_domain(conn, state)
        n = conn.execute(
            "SELECT (SELECT count(*) FROM domain.identities), (SELECT count(*) FROM domain.accounts),"
            " (SELECT count(*) FROM domain.service_statuses), (SELECT count(*) FROM domain.tickets)"
        ).fetchone()
        assert n is not None  # SELECT без FROM всегда возвращает ровно одну строку
    print(f"domain: пользователей {n[0]}, организаций {n[1]}, статусов {n[2]}, обращений {n[3]}")
    stats = index_from_config(cfg)  # повтор безопасен: id фрагментов детерминированные
    print(f"knowledge: документов {stats['documents']}, фрагментов {stats['chunks']},"
          f" действующих {stats['current']}, выведено из поиска {stats['retired']}")

if __name__ == "__main__":
    main()
