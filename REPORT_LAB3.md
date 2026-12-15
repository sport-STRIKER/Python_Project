# Отчёт ЛР3. Конкурентная обработка и состояние системы

## 1. Траектория и уровень

Выбрана траектория **AI и MLOps**, основной уровень. Углублённый уровень не
выполнялся. Использованы код ЛР1 (контракт `Analyzer`, `AnalysisService`,
`Submission`, `AnalysisReport`, `PipelineConfig`) и код ЛР2 (детерминированный
stub модели, MLflow-обвязка). Контракты ЛР1/ЛР2 не менялись: новый слой
`src/lab3/` использует их через импорт.

## 2. Что реализовано

### 2.1. Модель задания

`lab3.models.AnalysisJob` содержит обязательные поля:

- `job_id`, `submission_id`, `submission_hash`;
- `analyzer_id`, `config_hash`;
- `status`, `attempt_no`;
- `created_at`, `started_at`, `finished_at`;
- дополнительно: `idempotency_key`, `timeout_s`, `error_code`,
  `error_message`, `model_version`, `prompt_version`, `mlflow_run_id`,
  `batch_size`.

Статусы: `queued -> running -> succeeded | failed | timed_out`,
`queued -> cancelled`, `running -> cancelled`. Терминальные статусы назад не
переходят. `succeeded` невозможен без сохранённого `AnalysisReport`.

### 2.2. Разделение постановки и выполнения

- `AnalysisJobService.submit_analysis()` проверяет сдачу, идемпотентность,
  лимиты, создаёт job и кладёт его id в очередь.
- `lab3.executor.JobExecutor` запускает ровно `concurrency_limit` worker-корутин.
  Каждая берёт job из `asyncio.Queue(maxsize=queue_limit)` и выполняет его.
- Постановка не ждёт анализа; API возвращает 202.

### 2.3. Лимиты и переполнение очереди

- `concurrency_limit=3` — одновременно выполняются не более трёх job.
- `queue_limit` ограничивает число ожидающих job. При переполнении
  `ensure_capacity()` поднимает `QueueFullError` (`queue_full`), HTTP 429.
- Job не создаётся, но `Submission` уже сохранена в БД и не удаляется.
  Это проверено тестом: после 429 `GET /submissions/{id}/reports` возвращает
  200, а `store.list_jobs()` содержит только принятые job.

### 2.4. Модель конкурентности и замеры

Синхронный `analyze` ЛР1 вызывается в `ThreadPoolExecutor`; event loop
обслуживает HTTP/очередь и не блокируется CPU-анализом. Для модельных
адаптеров (внешний вызов, задержка сети) выбраны потоки: во время ожидания
ввода-вывода GIL свободен, а лимит одновременных обращений к модели задаётся
отдельным `ModelGate` (`max_model_concurrency`).

Замеры на одном наборе (20 job, 3 повтора, медиана) в
`artifacts/lab3/measurements.json`:

| Режим | Параллелизм | Wall time, s | Throughput, job/s | Ошибки |
|---|---:|---:|---:|---:|
| delay-io, последовательно | 1 | 1.054342830000678 | 18.969162051386206 | 0 |
| delay-io, конкурентно | 3 | 0.37545663899982173 | 53.26846810667129 | 0 |
| CPU, последовательно | 1 | 0.9037269039999956 | 22.130579394591198 | 0 |
| CPU, потоки | 3 | 1.0889251699991291 | 18.366734970425924 | 0 |
| CPU, процессы | 3 | 0.5002965309995488 | 39.9762915805987 | 0 |

Модель нагрузки: каждый I/O-job ждёт 50 мс; каждый CPU-job выполняет
40 000 раундов SHA-256. Значения взяты из нового
`artifacts/lab3/measurements.json` (медиана трёх повторов; `errors` — сумма
ошибок по повторам).

Выводы:

- На задержке 3 потока дают ускорение примерно **2.81x** и throughput
  **53.27 job/s** против **18.97 job/s**.
- На CPU потоки **медленнее** последовательного режима из-за GIL
  (1.0889 с против 0.9037 с), процессы дают **1.81x** относительно
  последовательного и **2.18x** относительно потоков.
- Поэтому в сервисной траектории для модельных I/O-вызовов используются
  потоки, а CPU-тяжёлые локальные анализаторы следует направлять в процессы.
  Управление job (статусы, лимиты, отмена) от выбора пула не зависит.
  Для CPU в `lab3.measurements` реализован и измерен process-вариант.

Ускорение не является обязательным; здесь оно объяснено моделью нагрузки.

### 2.5. Тайм-ауты и отмена

- У каждого job есть `timeout_s`. `asyncio.wait_for(asyncio.shield(future))`
  ограничивает ожидание. По тайм-ауту: `timed_out`, код
  `analysis_timeout`.
- Отмена до старта: job помечается `cancelled`, worker видит терминальный
  статус и не запускает адаптер.
- Отмена во время выполнения: `task.cancel()` + `adapter.request_cancel()`;
  адаптер получает `threading.Event`, прерывает ожидание, job становится
  `cancelled`.
- `asyncio.CancelledError` перехватывается только для записи статуса и
  **пробрасывается дальше**; тест `test_cancelled_error_is_not_swallowed`
  подтверждает статус `cancelled`.
- `JobExecutor.stop()` отменяет активные job, останавливает worker-корутины,
  опустошает очередь, закрывает пул и помечает оставшиеся `queued` как
  `cancelled`. После остановки `active_count == 0`, `pending_count == 0`.

### 2.6. Ошибки адаптера и политика обработки

Коды разделены:

| Ситуация | `status` | `error_code` |
|---|---|---|
| Тайм-аут | `timed_out` | `analysis_timeout` |
| Модель/провайдер недоступны | `failed` | `model_unavailable` |
| Невалидный ответ модели/отчёта | `failed` | `invalid_model_response` |
| Ошибка выполнения адаптера | `failed` | `adapter_error` |
| Анализатор не зарегистрирован | `failed` | `analyzer_not_found` |
| Отмена | `cancelled` | `cancelled` |
| Переполнение очереди | job не создаётся | `queue_full` (HTTP 429) |

Выбрана политика **collect-errors**: один провал не отменяет остальные job.
В тесте 2 успешных job сохраняют отчёты, а 4 job с разными ошибками получают
разные коды. Fail-fast не выбран, потому что пакетная проверка сдач должна
сохранять максимум результатов.

### 2.7. AI/MLOps-специфика

- `ModelGate` ограничивает число одновременных обращений к модельному
  адаптеру независимо от `concurrency_limit` исполнителя.
- `AnalysisConfig.batch_size` и `max_model_concurrency` входят в
  `config_hash`; изменение размера пакета — новая конфигурация.
- `GuardedModelAdapter.analyze_batch()` разбивает вход на пакеты
  фиксированного размера.
- Baseline (`model-stub`) и «внешний» адаптер (`model-external`) реализуют
  один контракт `AnalyzerAdapter`; тест показывает одинаковое управление job.
- В job сохраняются `model_version`, `prompt_version`, `config_hash` и ссылка
  на run (`mlflow_run_id`). По умолчанию используется **локальный JSON
  fallback** (`local://...`) — это не MLflow run и не выдаётся за него. При
  `LAB3_USE_MLFLOW=1` / `use_mlflow=True` включается `MlflowRunRecorder`:
  каждый job создаёт настоящий `mlflow://<run_id>` через
  `MlflowClient.create_run`, параметры/теги пишутся с явным `run_id`,
  завершение — через `set_terminated(run_id, ...)`. Глобальный
  `mlflow.start_run`/`end_run` не используется, поэтому одновременные job и
  завершение в обратном порядке не смешивают runs, теги, статусы и отчёты.
- Интеграционный тест `test_mlflow_runs_are_explicit_and_complete_in_reverse_order`
  проверяет реальный SQLite tracking URI, два заблокированных job, разные
  `run_id`, завершение в обратном порядке, `mlflow://` ссылки, `FINISHED` и
  `FAILED`, теги и артефакт `report.json`.
- API не возвращает токены и внутренние секреты провайдера.

## 3. Этап Б: хранение и интерфейс

### 3.1. SQLite-схема

`lab3.store.SQLiteJobStore` создаёт:

- `submissions` — `submission_id` (PK), assignment/student, `content_hash`,
  полный `payload_json`, `created_at`;
- `analysis_jobs` — все поля job, уникальный частичный индекс по
  `idempotency_key`;
- `analysis_reports` — `report_json` и ключевые поля отчёта, `job_id` уникален.

Оригинальная версия сдачи не меняется: повтор `submission_id` с тем же
`content_hash` возвращает существующую запись, с другим — `SubmissionConflictError`.

### 3.2. Границы транзакций

Все операции хранилища идут через `BEGIN IMMEDIATE ... COMMIT/ROLLBACK` под
одним `RLock`. Особенно важна `mark_succeeded()`:

1. `INSERT analysis_reports`;
2. `UPDATE analysis_jobs SET status='succeeded'`;
3. `COMMIT`.

Обе записи находятся в одной транзакции. Дополнительно trigger
`trg_succeeded_requires_report` запрещает `UPDATE` в `succeeded`, если отчёта
нет. Тест `test_sqlite_rollback_keeps_status_without_result` создаёт
принудительный сбой на `UPDATE`, после чего проверяет, что отчёт и статус
откатились вместе (`status=running`, `report=None`).

### 3.3. Идемпотентность

- `idempotency_key` уникален в БД.
- Повтор ключа с теми же `submission_hash`, `analyzer_id`, `config_hash`
  возвращает тот же job (`created=false`, HTTP 202).
- Тот же ключ с другой сдачей/анализатором/конфигурацией — `409 Conflict`.
- После `failed` клиент использует новый ключ: создаётся новая попытка,
  `attempt_no` увеличивается, история сохраняется.
- Проверка ключа выполняется до создания job и до обращения к каталогу, чтобы
  конфликт по ключу не маскировался ошибкой «анализатор не найден».

### 3.4. Рестарт и незавершённые попытки

`AnalysisJobService.start(recover=True)`:

- `running` job помечает `failed` с `error_code=interrupted` — процесс,
  который их выполнял, уже не управляет ими;
- весь persisted `queued`-backlog передаётся bounded-планировщику: в
  `asyncio.Queue` одновременно находится не более `queue_limit` id, остальные
  хранятся в `_backlog` как id (без asyncio-задач) и допускаются в очередь по
  одному при освобождении слота; множество `_owned_ids` исключает дубликаты;
  `start()` возвращает число реально принятых планировщиком job;
- отмена и `stop()` очищают очередь и backlog, не оставляя неуправляемых
  задач; после рестарта доступна вся история и сохранённые отчёты.

Тесты `test_restart_recovers_queued_job_and_marks_running_interrupted` и
`test_restart_drains_recovery_backlog_bounded` проверяют оба случая на
файловой SQLite. Второй тест создаёт 5 queued jobs при `concurrency_limit=1`,
`queue_limit=2` и подтверждает, что все 5 завершаются без повторного
рестарта, очередь не превышает лимит, а `recovered == 5`.

### 3.5. FastAPI и доступ

Маршруты:

- `POST /submissions` — 201;
- `POST /submissions/{id}/analysis` — 202, `idempotency_key` в теле;
- `GET /jobs/{id}`;
- `GET /submissions/{id}/reports`;
- `POST /jobs/{id}/cancel`;
- `GET /health`.

Auth-адаптер `StaticTokenAuth` читает opaque-токены из `data/auth.json`.
`Principal` — `student` или `teacher`. Правила:

- student видит только сдачу со своим `student_id`;
- teacher видит только сдачу своего `assignment_id`;
- чужой объект отдаёт 404, факт его существования не раскрывается;
- `student_id` из тела запроса игнорируется и заменяется principal;
- отсутствие/неверный токен — 401;
- токены не попадают в ответы.

Проверены сценарии: свой отчёт, чужой отчёт, teacher другого задания,
teacher своего задания, конфликт идемпотентности, 429 при переполнении.

## 4. Тесты

Добавлено 25 тестов ЛР3 (всего в проекте 234):

```bash
pytest -v
```

Ключевые проверки:

| Проверка | Тест |
|---|---|
| 20 job, лимит 3, очередь 17 | `test_twenty_jobs_with_limit_three` |
| Переполнение очереди и сохранение сдачи | `test_queue_overflow_is_explicit_and_submission_survives` |
| Отмена до старта | `test_cancel_before_start_does_not_run_adapter` |
| Отмена во время выполнения | `test_cancel_running_job_and_no_managed_tasks_left` |
| Тайм-аут | `test_timeout_has_dedicated_status_and_code` |
| Разные коды ошибок, collect-errors | `test_adapter_errors_have_distinct_codes_and_do_not_lose_results` |
| Лимит обращений к модели | `test_model_concurrency_is_limited_independently_of_executor` |
| Остановка без «осиротевших» задач | `test_executor_stop_leaves_no_running_tasks` |
| `CancelledError` не проглочен | `test_cancelled_error_is_not_swallowed` |
| Контракт in-memory/SQLite | `test_store_contract_memory_and_sqlite` |
| Rollback | `test_sqlite_rollback_keeps_status_without_result` |
| Идемпотентность и 409 | `test_idempotency_repeat_and_conflict` |
| Повтор после failed | `test_retry_after_failure_uses_new_key_and_attempt_number` |
| Рестарт | `test_restart_recovers_queued_job_and_marks_running_interrupted` |
| Bounded-дренаж всего recovery backlog (5/queue_limit=2) | `test_restart_drains_recovery_backlog_bounded` |
| MLflow: явный run_id, обратное завершение, terminal data | `test_mlflow_runs_are_explicit_and_complete_in_reverse_order` |
| HTTP-доступ | `test_http_access_control_idempotency_and_reports` |
| HTTP 429 и cancel во время выполнения (свежие адаптеры) | `test_http_queue_overflow_and_cancel` |
| CLI и чтение после нового процесса | `test_cli_submit_analyze_status_report_persists` |
| Замеры | `test_benchmark_has_delay_and_cpu_rows` |
| Failure-injection: ненулевые CPU errors | `test_benchmark_counts_injected_cpu_failures` |

Тесты не используют случайные `sleep`: синхронизация через
`threading.Event`/`threading.Condition`, `asyncio.Event`, `asyncio.wait_for`
и `asyncio.to_thread(adapter.wait_for_started, ...)`. Задержка адаптера —
управляемая, а не случайная.

## 5. Замеры

Скрипт: `.venv/bin/python -m lab3 benchmark --jobs 20 --delay 0.05 --repeats 3
--output artifacts/lab3/measurements.json` (реализация —
`src/lab3/measurements.py`).

Фактические значения приведены в разделе 2.4. Файл
`artifacts/lab3/measurements.json` обновлён этим запуском и содержит все три
повтора и медианы. Ошибки считаются по фактическим исключениям/статусам для
всех режимов (sequential/threads/processes), а не константой; для штатного
прогона `errors=0` во всех строках. Failure-injection тест с одним сбойным
CPU-job подтверждает `errors=1` в каждом из трёх CPU-режимов и `0` в delay.
Нагрузка одинаковая: 20 job, 50 мс задержки, 3 повтора.

## 6. Подготовка к защите

**Как отменить job во время обработки.** Через API:

```bash
curl -X POST -H 'Authorization: Bearer <student-token>' \
  http://127.0.0.1:8000/jobs/<job_id>/cancel
```

Исполнитель находит активную asyncio-задачу, вызывает `task.cancel()`,
устанавливает cancel-event адаптера и `future.cancel()`. Обработчик
`CancelledError` записывает `cancelled` и пробрасывает исключение. Job не
остаётся в `running`; поток адаптера завершает ожидание.

**Как открыть сохранённый отчёт после рестарта.** Остановить процесс,
запустить новый с тем же `--db` (или `LAB3_DB_PATH`), выполнить
`python -m lab3 report --submission-id <id> --db <path>` либо
`GET /submissions/{id}/reports`. Данные читаются из таблиц
`analysis_jobs`/`analysis_reports`; исходная сдача не перезаписывалась.

**Состояния job.** `queued` — принят и ждёт; `running` — адаптер вызван;
`succeeded` — отчёт и статус записаны одной транзакцией; `failed` — ошибка
адаптера/модели; `timed_out` — превышен `timeout_s`; `cancelled` — отменён до
или во время выполнения. Переходы только вперёд.

**Граница транзакции.** `mark_succeeded`: вставка отчёта и обновление статуса
в одном `BEGIN IMMEDIATE`. Trigger не даёт получить `succeeded` без отчёта.
`mark_running`, `mark_failed`, `mark_cancelled` — отдельные короткие
транзакции.

**Модель конкурентности.** asyncio-очередь + фиксированное число worker-ов +
`ThreadPoolExecutor` для синхронного анализа. Лимит модели — отдельный
`ModelGate`. Замеры: I/O-потоки дают 2.81x, CPU-процессы — 1.81x; поэтому
потоки для модели, процессы для CPU.

## 7. Известные ограничения

- SQLite и очередь рассчитаны на один процесс; конкурентная постановка
  одного ключа из нескольких процессов и durable-очередь не реализованы
  (углублённый уровень).
- Поток, который не проверяет cancel-event, нельзя принудительно убить
  средствами Python; тестовый и модельный адаптеры проверяют event.
- `running` job после аварийного рестарта не возобновляется, а помечается
  `failed/interrupted`, чтобы не выполнить анализ дважды.
- Повторы временных ошибок не реализованы — это ЛР4.
- Внешняя модель в этой работе представлена stub-адаптером; замена на
  настоящий адаптер не меняет управление job.
- По умолчанию run-ссылка — локальный JSON fallback (`local://`), а не
  MLflow; настоящий MLflow включается `use_mlflow=True`/`LAB3_USE_MLFLOW=1`
  и не является обязательным для базового режима.
- CPU-путь с процессами измерен в benchmark; production-исполнитель
  использует `ThreadPoolExecutor` для модельных I/O-адаптеров.
- В проектном `.venv` метаданные editable-пакета могут показывать 0.2.0
  (при `pyproject.toml` 0.3.0); чистая установка проверяется отдельно.

## 8. Фактический прогон проверок

Команда `pytest -v` (полный набор, вывод сокращён до итоговой строки):

```text
tests/test_lab3_http.py ..                                               [ 78%]
tests/test_lab3_measurements.py ....                                     [ 79%]
tests/test_lab3_runs.py .                                                [ 80%]
tests/test_lab3_stage_a.py .........                                     [ 84%]
tests/test_lab3_stage_b.py .........                                     [ 88%]
...
====================== 234 passed, 23 warnings in 45.16s =======================
```

Команда `./scripts/verify.sh`:

```text
234 passed, 23 warnings in 58.53s

== CLI: valid corpus ==
accepted=3 duplicate=0 errors=0

== CLI: invalid corpus ==
accepted=1 duplicate=1 errors=6

== CLI: manifest ==
entries=3

== AI/MLOps functionality demo ==
All checks passed: 62.
PASS checks: 62

All checks passed.
```

Штатный `pytest --cov --cov-report=term-missing` даёт
`TOTAL 841 0 124 0 100%` — это покрытие **только ЛР1** (`source_pkgs =
["lab1"]`), exit code 0. Отдельный
`.venv/bin/python -m pytest --cov=src --cov-report=term-missing` даёт
фактическое покрытие всего `src` **91.78%** и exit code 1 из-за
`fail_under = 100`; конфигурация не подгонялась и 100% для всего `src` не
заявляется.

## 9. Воспроизводимость

```bash
cd /home/tigran/Python_Lab/lab3/Python_Lab
# Python >=3.11; проверенный вариант — uv + Python 3.12.16.
# В проектном .venv нет pip.
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,mlops]"
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q
.venv/bin/python -m pytest -v
.venv/bin/python -m pytest --cov --cov-report=term-missing
.venv/bin/python -m pytest --cov=src --cov-report=term-missing  # 91.78%, exit 1
.venv/bin/python -m lab3 benchmark --jobs 20 --delay 0.05 --repeats 3 \
  --output artifacts/lab3/measurements.json
```

Чистая не-editable установка пакета проверена во временном venv Python
3.12.16 вне репозитория (`uv pip install <путь>`), метаданные —
`lab1-submissions==0.3.0`, `lab3 --help` выполнен успешно; временное
окружение после проверки удалено. Ожидаемо: `234 passed`; измерения
воспроизводимы по медиане, точные секунды зависят от машины. База и
run-артефакты (`artifacts/lab3/*.db`, `artifacts/lab3/runs/`) исключены из
Git; `measurements.json` включён как результат замеров.
