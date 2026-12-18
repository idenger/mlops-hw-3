-- Схема БД NimbusDesk: таблицы агента (public) и учебного сервиса (domain).
-- Все CREATE идемпотентны: файл применяется при каждом старте сервисов и в seed.

-- Сериализуем одновременное применение схемы (domain, agent и seed стартуют рядом)
SELECT pg_advisory_xact_lock(4242);

CREATE SCHEMA IF NOT EXISTS domain;

-- ===================== NimbusDesk (domain) =====================

CREATE TABLE IF NOT EXISTS domain.identities (
    user_id   text PRIMARY KEY,
    tenant_id text NOT NULL,
    role      text NOT NULL CHECK (role IN ('user', 'operator'))
);

CREATE TABLE IF NOT EXISTS domain.accounts (
    tenant_id         text PRIMARY KEY,
    name              text NOT NULL,
    plan              text NOT NULL,
    region            text NOT NULL,
    storage_used_gib  numeric NOT NULL,
    storage_limit_gib numeric NOT NULL
);

CREATE TABLE IF NOT EXISTS domain.service_statuses (
    service_id  text NOT NULL,
    region      text NOT NULL,
    status      text NOT NULL,
    incident_id text,
    description text NOT NULL,
    PRIMARY KEY (service_id, region)
);

-- Новые обращения получают номера T1000, T1001, ... (исходные - T100..T200)
CREATE SEQUENCE IF NOT EXISTS domain.ticket_seq START 1000;

CREATE TABLE IF NOT EXISTS domain.tickets (
    ticket_id       text PRIMARY KEY DEFAULT 'T' || nextval('domain.ticket_seq'),
    user_id         text NOT NULL REFERENCES domain.identities,
    tenant_id       text NOT NULL REFERENCES domain.accounts,
    service_id      text,
    subject         text NOT NULL,
    description     text NOT NULL,
    priority        text NOT NULL DEFAULT 'P3',
    status          text NOT NULL DEFAULT 'open',
    idempotency_key text UNIQUE,  -- повтор создания с тем же ключом вернёт этот же тикет
    request_hash    text,         -- тот же ключ с другим содержимым -> конфликт
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Управляемые сбои для тестов, например lost_write_response_once
CREATE TABLE IF NOT EXISTS domain.faults (
    name      text PRIMARY KEY,
    remaining int NOT NULL DEFAULT 1   -- сколько раз ещё сработать
);

-- ===================== Агент (public) =====================

CREATE TABLE IF NOT EXISTS dialogs (
    dialog_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    text NOT NULL,
    session    text NOT NULL,          -- имя диалога от клиента: demo, s1, ...
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, session)          -- у каждого пользователя свои диалоги
);

-- Запросы к агенту: сообщения (chat) и попытки подтверждения (confirm)
CREATE TABLE IF NOT EXISTS agent_requests (
    request_id      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kind            text NOT NULL CHECK (kind IN ('chat', 'confirm')),
    dialog_id       uuid NOT NULL REFERENCES dialogs,
    user_id         text NOT NULL,
    idempotency_key text NOT NULL,
    message         text NOT NULL,     -- текст сообщения или proposal_id для confirm
    proposal_id     uuid,              -- для confirm: какое предложение подтверждаем
    status          text NOT NULL DEFAULT 'running'
                    CHECK (status IN ('running', 'completed', 'failed', 'timeout', 'cancelled', 'limit_exceeded')),
    error           text,
    answer          text,              -- итоговый ответ: отдаём при повторе с тем же ключом
    sources         jsonb NOT NULL DEFAULT '[]',
    preset          text NOT NULL,
    config_version  text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    finished_at     timestamptz,
    ttft_ms         int,               -- NULL, если содержательного текста не было
    duration_ms     int
);

-- Повтор сообщения с тем же ключом -> сохранённый результат (для confirm ключи не уникальны:
-- каждая попытка - отдельная строка, идемпотентность записи держится на proposal_id)
CREATE UNIQUE INDEX IF NOT EXISTS agent_requests_chat_key
    ON agent_requests (user_id, idempotency_key) WHERE kind = 'chat';

-- Один выполняющийся запрос на диалог: второй одновременный получит HTTP 409
CREATE UNIQUE INDEX IF NOT EXISTS agent_requests_one_running
    ON agent_requests (dialog_id) WHERE status = 'running';

-- История диалога. Обе реплики пишутся одной транзакцией только при успешном
-- завершении запроса, поэтому незавершённый ответ в историю не попадает.
CREATE TABLE IF NOT EXISTS messages (
    message_id bigserial PRIMARY KEY,
    dialog_id  uuid NOT NULL REFERENCES dialogs,
    request_id uuid NOT NULL REFERENCES agent_requests,
    role       text NOT NULL CHECK (role IN ('user', 'assistant')),
    content    text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_dialog ON messages (dialog_id, message_id);

-- Трассы: снимки этапов одного запроса (без токенов и ключей)
CREATE TABLE IF NOT EXISTS trace_events (
    event_id    bigserial PRIMARY KEY,
    request_id  uuid NOT NULL REFERENCES agent_requests ON DELETE CASCADE,
    stage       text NOT NULL,         -- retrieval, memory, llm, tool, guard, final, ...
    payload     jsonb NOT NULL,
    duration_ms int,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS trace_events_request ON trace_events (request_id, event_id);

-- Проекты обращений. Текст неизменяем: правка = новое предложение, старое -> superseded.
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    dialog_id    uuid NOT NULL REFERENCES dialogs,
    user_id      text NOT NULL,
    request_id   uuid NOT NULL REFERENCES agent_requests,  -- где подготовлено
    service_id   text,
    subject      text NOT NULL,
    description  text NOT NULL,
    priority     text NOT NULL DEFAULT 'P3',
    content_hash text NOT NULL,        -- sha256 текста: подтверждение привязано к содержимому
    status       text NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'superseded', 'confirmed', 'created')),
    confirm_key  text,                 -- ключ подтверждения от клиента (--key)
    ticket_id    text,                 -- номер из NimbusDesk после успешной записи
    created_at   timestamptz NOT NULL DEFAULT now(),
    confirmed_at timestamptz
);

-- Долговременная память. Источник истины здесь, в Qdrant только векторы
-- (point id = fact_id, в payload user_id и version).
CREATE TABLE IF NOT EXISTS memory_facts (
    fact_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    text NOT NULL,
    key        text NOT NULL,          -- например client_os
    value      text NOT NULL,
    version    int NOT NULL DEFAULT 1, -- растёт при каждом изменении
    deleted    boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, key)
);
