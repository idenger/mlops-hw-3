# NimbusDesk: LLM-агент поддержки (ДЗ 3 по ML Ops)

Агент отвечает по документам базы знаний, проверяет текущие данные через API NimbusDesk, запоминает явно заданные факты пользователя и создаёт обращения только после отдельного подтверждения. Ответ идёт потоком (SSE).

- Условие: [ASSIGNMENT.md](ASSIGNMENT.md)
- Отчёт: [reports/REPORT.md](reports/REPORT.md)
- Устройство проекта, решения, все команды: [NIMBUS.md](NIMBUS.md)

## Стек

Docker Compose, всё локально на одной видеокарте (проверено на RTX 4070 12 ГБ, стек занимает 10-11 ГБ видеопамяти):

- vLLM с моделью `cyankiwi/Qwen3.5-9B-AWQ-4bit`;
- эмбеддинги `intfloat/multilingual-e5-large` на CPU (FastEmbed);
- Qdrant - векторы документов и памяти;
- PostgreSQL - диалоги, запросы, трассы, память, данные NimbusDesk;
- FastAPI, Python 3.14, конфиг на Hydra.

## Запуск

Нужны Docker с поддержкой NVIDIA GPU и `make`.

```bash
make env       # создать .env из .env.example (секреты генерируются)
make up        # собрать и поднять стек; первый раз скачивается ~8,5 ГБ весов модели
make seed      # загрузить данные NimbusDesk и проиндексировать документы (первый раз ~5 мин: модель эмбеддингов 2,1 ГБ)
make health    # проверить сервисы
make chat Q="Пройдёт ли один файл 1025 МиБ на Team?"
```

Проверки и эксперимент:

```bash
make test                   # 37 контрактных тестов с имитатором модели
make eval CONFIG=baseline   # 12 сценариев на настоящей модели
make eval CONFIG=candidate
make compare                # сравнение по критерию из conf/evaluation
make load CONCURRENCY=4     # нагрузка
```

`make eval` и `make load` очищают диалоги, память и обращения стенда. Результаты сохраняются в `results/`. Все команды: `make help`.
