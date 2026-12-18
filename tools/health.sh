#!/usr/bin/env bash

# Проверка стенда nimbus-desk: postgres, qdrant, domain, agent и отдельно LLM.
# Код выхода 1, если не отвечает что-то обязательное (LLM не обязательна для старта).
set -u

# Читаем порты из .env через grep (без source, как в hw2)
read_env() { [ -f .env ] && grep -E "^$1=" .env | head -n1 | cut -d= -f2- || true; }
AGENT_PORT="${AGENT_PORT:-$(read_env AGENT_PORT)}"
DOMAIN_PORT="${DOMAIN_PORT:-$(read_env DOMAIN_PORT)}"

fail=0
check() {  # check <имя> <команда...>
  local name=$1; shift
  if "$@" >/dev/null 2>&1; then echo "  ok    $name"; else echo "  FAIL  $name"; fail=1; fi
}

echo "== сервисы =="
check postgres docker compose exec -T postgres pg_isready -q
check qdrant   curl -fsS http://localhost:6333/readyz
check domain   curl -fsS "http://localhost:${DOMAIN_PORT:-8001}/health"
check agent    curl -fsS "http://localhost:${AGENT_PORT:-8000}/health"

echo "== LLM =="
if curl -fsS http://localhost:8003/v1/models >/dev/null 2>&1; then
  echo "  ok    vllm"
else
  echo "  нет   vllm (модель ещё грузится или не запущена)"
fi
exit $fail
