.DEFAULT_GOAL := help
.PHONY: help env up down restart build ps logs health config schema seed index search ask chat confirm request remember forget memory rebuild-memory eval compare load psql validate clean test

# Хостовый python: нужен только для tools/*.py (стандартная библиотека)
PY ?= python3
# Пресет агента: make up CONFIG=candidate. Передаётся в compose (NIMBUS_PRESET).
CONFIG ?= baseline
export CONFIG
# Сервис для make logs S=agent (пусто = все)
S ?=
ROLE ?= user
U ?= alice
SESSION ?= debug
ID ?=
KEY ?=
NAME ?=
VALUE ?=
# Доп. аргументы pytest для make test, например T="-k memory"
T ?=
# Набор сценариев для make eval: eval (12 из conf/evaluation) или dev; CASES - выбранные через запятую
SET ?= eval
CASES ?=
# Параллелизм для make load
CONCURRENCY ?= 1
# Версия кода в результатах оценки: коммит и признак незакоммиченных изменений
GIT_REV := $(shell git rev-parse --short HEAD 2>/dev/null || echo none)$(shell git status --porcelain 2>/dev/null | grep -q . && echo -dirty)
export GIT_REV


help:  ## Показать это сообщение
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

# .env создаётся или дополняется, когда .env.example новее
.env: .env.example
	@$(PY) tools/make_env.py

env:  ## Создать .env или дописать в него новые ключи из .env.example
	@$(PY) tools/make_env.py

up: .env  ## Собрать и поднять стенд (CONFIG=baseline|candidate), дождаться готовности
	docker compose up -d --build --wait --wait-timeout 300
	@echo ">> стенд поднят, пресет: $(CONFIG)"

down:  ## Остановить стенд (данные в томах сохраняются)
	docker compose down

restart:  ## Перезапустить domain и agent (после правки кода) и дождаться готовности
	docker compose restart domain agent
	docker compose up -d --no-recreate --wait --wait-timeout 60 domain agent

build:  ## Пересобрать образ domain/agent
	docker compose build

ps:  ## Статус сервисов
	docker compose ps

logs:  ## Логи (follow), например: make logs S=agent
	docker compose logs -f --tail 100 $(S)

health:  ## Проверить postgres, qdrant, domain, agent и доступность LLM
	@bash tools/health.sh

config:  ## Показать конфиг и config_version работающего агента
	docker compose exec agent python -m nimbus.config

schema:  ## Применить схему БД (идемпотентно)
	docker compose exec agent python -m nimbus.storage.db

seed:  ## Загрузить исходное состояние NimbusDesk (повтор сохраняет новые обращения)
	docker compose exec agent python -m nimbus.seed

index:  ## Переиндексировать базу знаний: make index [FILES="data/knowledge.jsonl ..."]
	docker compose exec agent python -m nimbus.agent.rag index $(FILES)

search:  ## Поиск по базе знаний: make search Q="вопрос" [TENANT=aurora] [ROLE=operator]
	docker compose exec agent python -m nimbus.agent.rag search "$(Q)" --tenant "$(TENANT)" --role $(ROLE)

ask:  ## Вопрос агенту без API (отладка): make ask Q="вопрос" [U=alice] [SESSION=debug]
	docker compose exec agent python -m nimbus.agent.debug --user $(U) --session $(SESSION) "$(Q)"

chat:  ## Вопрос агенту через API (SSE): make chat Q="вопрос" [U=alice] [SESSION=debug]
	docker compose exec agent python -m nimbus.client --user $(U) chat $(SESSION) "$(Q)"

confirm:  ## Подтвердить предложение: make confirm ID=<proposal_id> KEY=<ключ> [U=alice] [SESSION=debug]
	docker compose exec agent python -m nimbus.client --user $(U) confirm $(SESSION) $(ID) $(if $(KEY),--key $(KEY))

request:  ## Состояние и трасса запроса: make request ID=<request_id> [U=alice]
	docker compose exec agent python -m nimbus.client --user $(U) request $(ID)

remember:  ## Сохранить или изменить факт памяти: make remember NAME=client_os VALUE="Linux" [U=alice]
	docker compose exec agent python -m nimbus.client --user $(U) remember $(NAME) "$(VALUE)"

forget:  ## Удалить факт памяти: make forget NAME=client_os [U=alice]
	docker compose exec agent python -m nimbus.client --user $(U) forget $(NAME)

memory:  ## Факты памяти пользователя: make memory [U=alice]
	docker compose exec agent python -m nimbus.client --user $(U) memory

rebuild-memory:  ## Привести индекс памяти в Qdrant в соответствие с PostgreSQL
	docker compose exec agent python -m nimbus.agent.memory rebuild

eval:  ## Сценарии на настоящей модели, стенд сбрасывается: make eval [CONFIG=candidate] [SET=dev] [CASES=dev-05,dev-08]
	docker compose up -d --wait --force-recreate agent	# свежий процесс агента с текущими файлами
	@mkdir -p results
	docker compose run --rm --user "$$(id -u):$$(stat -c %g /var/run/docker.sock)" eval \
		python -m nimbus.evaluation.run --set $(SET) $(if $(CASES),--cases $(CASES))

compare:  ## Сравнить последние eval-прогоны baseline и candidate по критерию из conf/evaluation
	docker compose run --rm --no-deps --user "$$(id -u):$$(id -g)" eval python -m nimbus.evaluation.compare

load:  ## Нагрузка на настоящей модели, стенд сбрасывается: make load [CONFIG=baseline] CONCURRENCY=4
	docker compose up -d --wait --force-recreate agent	# свежий процесс агента с текущими файлами
	@mkdir -p results
	docker compose run --rm --user "$$(id -u):$$(id -g)" eval python -m nimbus.evaluation.load --concurrency $(CONCURRENCY)

psql:  ## Открыть psql в базе стенда
	docker compose exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

validate:  ## Проверить целостность выданных данных (data/)
	$(PY) tools/validate_data.py

clean:  ## Удалить данные стенда: БД и Qdrant (кэши моделей остаются)
	docker compose down
	-docker volume rm nimbus-desk_pg_data nimbus-desk_qdrant_data

test:  ## Контрактные тесты с имитатором модели и отдельной БД: make test [T="-k memory"]
	docker compose run --rm --build tests pytest -q -p no:cacheprovider $(T)
