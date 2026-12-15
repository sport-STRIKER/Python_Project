# Лабораторные работы 1–3: приём работ, анализ сходства и bounded-исполнитель

ЛР1: приём и валидация сдач, in-memory репозиторий, импорт корпуса с
manifest, контракт `Analyzer`, реестр фабрик, центральный сервис анализа,
`LengthAnalyzer`, `TemplateAnalyzer`, `AIDeclarationAnalyzer`, локальный
анализатор требований и детерминированный stub ML/LLM-модели.

ЛР2 (траектория **ML и MLOps**, основной уровень): учебный корпус пар,
потоковое чтение JSONL, token baseline на 3-граммах с Jaccard, TF-IDF с
косинусным сходством, top-k кандидатов, порог `review_required`,
логистическая регрессия, метрики на Test, разбор ошибок, профилирование и
логирование в MLflow. Углублённый уровень не выполнялся.

ЛР3 (траектория **AI и MLOps**, основной уровень): `AnalysisJob` с
ограниченным исполнителем, `concurrency_limit`/`queue_limit`, тайм-ауты,
отмена, отдельные коды ошибок модели, SQLite-история, атомарная запись
`succeeded + report`, идемпотентность, восстановление незавершённых job
после рестарта, FastAPI с учебным токен-адаптером `student/teacher` и CLI.
Подробности, измерения и защита — в `REPORT_LAB3.md`.

## Быстрый запуск ЛР3

```bash
cd /home/tigran/Python_Lab/lab3/Python_Lab

# Нужен Python >=3.11. Проверенный вариант — uv + Python 3.12.16.
# В проектном .venv нет pip, поэтому используйте uv (или python3.12 -m venv).
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,mlops]"

# Все тесты (в pyproject addopts="-q"; -o addopts="" даёт полный вывод)
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q

# CLI: сохранить сдачу, выполнить анализ, прочитать историю
# (payload — один JSON-объект; data/submissions.jsonl — пример JSONL-корпуса)
cat > /tmp/submission.json <<'JSON'
{
  "submission_id": "demo-1",
  "assignment_id": "lab1-python-core",
  "content": {
    "text": "Line one.\n\nLine three.",
    "code": "def solve(data):\n    result = []\n    return result"
  },
  "ai_declaration": {"used": true, "tools": ["ChatGPT"], "details": "demo"}
}
JSON
.venv/bin/python -m lab3 submit --file /tmp/submission.json --student-id student-1 --db artifacts/lab3/lab3.sqlite3
.venv/bin/python -m lab3 analyze --submission-id demo-1 --analyzer model-stub --db artifacts/lab3/lab3.sqlite3
.venv/bin/python -m lab3 status --job-id <job-id> --db artifacts/lab3/lab3.sqlite3
.venv/bin/python -m lab3 report --submission-id demo-1 --db artifacts/lab3/lab3.sqlite3

# HTTP API (учебные токены лежат в data/auth.json; в примере — placeholder)
.venv/bin/uvicorn lab3.api:create_app --factory --port 8000
curl -H 'Authorization: Bearer <student-token>' \
     http://127.0.0.1:8000/submissions/<id>/reports

# Замеры wall time / throughput / errors
.venv/bin/python -m lab3 benchmark --jobs 20 --delay 0.05 --repeats 3 \
    --output artifacts/lab3/measurements.json
```

## Структура проекта

```text
.
├── data/
│   ├── assignments.json
│   ├── auth.json              # учебные opaque-токены student/teacher
│   ├── corpus.jsonl
│   ├── invalid_submissions.jsonl
│   └── submissions.jsonl
├── materials/                 # PDF-методички
├── artifacts/lab2/            # метрики, разбиение, ошибки, профиль
├── artifacts/lab3/            # measurements.json; SQLite/runs игнорируются git
├── src/
│   ├── lab1/                  # ЛР1
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── cli.py
│   │   ├── models.py
│   │   ├── exceptions.py
│   │   ├── hashing.py
│   │   ├── parser.py
│   │   ├── repository.py
│   │   ├── intake.py
│   │   ├── importing.py
│   │   ├── assignments.py
│   │   ├── corpus.py
│   │   ├── config.py
│   │   ├── manifest.py
│   │   ├── feedback.py
│   │   ├── sources.py
│   │   └── analysis/
│   │       ├── contracts.py
│   │       ├── length.py
│   │       ├── template.py
│   │       ├── ai_declaration.py
│   │       ├── requirements.py
│   │       ├── model_stub.py
│   │       ├── registry.py
│   │       └── service.py
│   ├── lab2/                  # ЛР2
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── cli.py
│   │   ├── corpus.py
│   │   ├── experiment.py
│   │   ├── generator.py
│   │   ├── pairs.py
│   │   ├── profiling.py
│   │   ├── tfidf.py
│   │   ├── tokenizer.py
│   │   └── tracking.py
│   └── lab3/                  # ЛР3
│       ├── __init__.py
│       ├── __main__.py
│       ├── api.py             # FastAPI routes
│       ├── auth.py            # StaticTokenAuth, Principal
│       ├── adapters.py        # baseline/model/test adapters
│       ├── catalog.py         # analyzer specs + config_hash
│       ├── cli.py             # submit/analyze/status/report/cancel
│       ├── errors.py          # коды queue_full/timeout/model_unavailable/...
│       ├── executor.py        # asyncio.Queue + ThreadPoolExecutor
│       ├── measurements.py    # wall time, throughput, errors
│       ├── models.py          # AnalysisJob, JobStatus, AnalysisConfig
│       ├── runs.py            # local/MLflow run reference
│       ├── runtime.py         # сборка зависимостей
│       ├── service.py         # постановка, idempotency, отмена
│       └── store.py           # SQLiteJobStore + InMemoryJobStore
├── tests/
│   ├── conftest.py
│   ├── test_models.py
│   ├── test_parser.py
│   ├── test_intake.py
│   ├── test_cli.py
│   ├── test_sources.py
│   ├── test_analyzers.py
│   ├── test_config_manifest.py
│   ├── test_integration_real_data.py
│   ├── test_demo_script.py
│   ├── test_lab2_stage_a.py
│   ├── test_lab2_stage_b.py
│   ├── test_lab3_stage_a.py
│   ├── test_lab3_stage_b.py
│   ├── test_lab3_http.py
│   ├── test_lab3_measurements.py
│   └── test_lab3_runs.py
├── scripts/
│   ├── verify.sh
│   ├── verify_lab2.sh
│   ├── demo_ai_mlops.py
│   ├── generate_corpus.py
│   └── run_lab2.py
├── pyproject.toml
├── README.md
├── REPORT.md
├── REPORT_LAB2.md
├── REPORT_LAB3.md
├── CODE_EXPLANATION.md
├── STUDY_GUIDE.md
└── AI_USAGE.md
```

## Требования

- Python **>=3.11** (`requires-python = ">=3.11"` в `pyproject.toml`).
  Проверено на Python **3.12.16** (проектный `.venv`, создан через `uv`).
- На машине системный `python3` — 3.8.10; он не поддерживается и не должен
  использоваться для тестов/установки. Команды `python` в системе нет.
- Сетевой доступ к PyPI для установки зависимостей.
- В проверенном `.venv` нет `pip`: используйте `uv` или явный Python >=3.11
  с venv/pip. Проверенные версии окружения: pytest 9.2.0, pytest-cov 7.1.0,
  pydantic 2.14.4, fastapi 0.168.0, uvicorn 0.56.0, httpx 0.29.0,
  mlflow-skinny 3.18.1, scikit-learn 1.10.0.

Зависимости пакета: `pydantic>=2.7,<3`, `fastapi>=0.115,<1`,
`uvicorn>=0.30,<1`.

Dev-зависимости: `pytest>=8`, `pytest-cov>=5`, `scikit-learn>=1.4,<2`,
`httpx>=0.27,<1`.

MLOps-дополнение: `mlflow-skinny>=2.14,<4`, `sqlalchemy>=2.0,<3`,
`alembic>=1.13,<2`.

## Установка в чистом окружении

Проверенный сценарий (Python 3.12.16, `uv`):

```bash
cd /home/tigran/Python_Lab/lab3/Python_Lab

# Создать venv с Python >=3.11 (в проверенном окружении — 3.12.16)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,mlops]"
```

Альтернатива, если в системе есть `python3.12` с `venv` и `pip`:

```bash
cd /home/tigran/Python_Lab/lab3/Python_Lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,mlops]"
```

Не используйте системный `python3` (3.8.10): проект требует Python >=3.11.

Проверка установки:

```bash
.venv/bin/python -c "import lab3; print(lab3.__all__[0])"
.venv/bin/python -m lab1 --help
.venv/bin/python -m lab3 --help
```

Чистая установка пакета (не editable) проверена отдельно во временном venv
Python 3.12.16 вне репозитория:
`uv pip install <путь к проекту>` установил `lab1-submissions==0.3.0`, и
`lab3 --help` отработал из `/tmp`-окружения. В текущем проектном `.venv`
метаданные editable-установки могут показывать старую версию `0.2.0`, а
тесты импортируют `src` через `pythonpath = ["src"]`; это не заменяет
проверку чистой установки.

## Запуск CLI

Импорт корректного файла:

```bash
python -m lab1 import data/submissions.jsonl
```

Импорт файла с повреждённой строкой, ошибками схемы, дубликатом и
конфликтом:

```bash
python -m lab1 import data/invalid_submissions.jsonl
```

Запись manifest корпуса:

```bash
python -m lab1 import data/submissions.jsonl \
  --manifest build/manifest.json \
  --processing-version lab1-v1 \
  --manifest-version 1.0
```

Запись корпуса принятых сдач:

```bash
python -m lab1 import data/submissions.jsonl \
  --corpus build/corpus.jsonl \
  --processing-version lab1-v1
```

CLI выводит JSON с ключами `accepted`, `duplicate`, `errors`. Ошибки
содержат `line`, `code`, `field`, `message`. Повреждённая JSON-строка не
прерывает обработку остальных строк. Код возврата `0` означает, что файл
обработан; ошибки уровня строк отражаются в отчёте. Код возврата `2`
используется при ошибке доступа к файлу.

Пример отчёта:

```json
{
  "accepted": [
    {
      "submission_id": "sub-1001",
      "assignment_id": "lab1-python-core",
      "content_hash": "7d9247c2056d8a5b6448c3e1f0b24924a17415f41a8b5979086ccd86b2f38350",
      "line": 1
    }
  ],
  "duplicate": [],
  "errors": [
    {
      "line": 2,
      "code": "submission_schema_error",
      "field": "submitted_at",
      "message": "Input should have timezone info"
    }
  ]
}
```

## Формат данных

Одна строка JSONL — одна версия сдачи. Новая версия работы получает новый
`submission_id`.

```json
{
  "submission_id": "sub-1001",
  "assignment_id": "lab1-python-core",
  "student_id": "student-001",
  "submitted_at": "2026-02-10T12:00:00+03:00",
  "content": {
    "text": "Текст отчёта",
    "code": "def solve(data):\n    return result"
  },
  "ai_declaration": {
    "used": true,
    "tools": ["ChatGPT"],
    "details": "Использован для объяснения Pydantic."
  }
}
```

`assignments.json` содержит требования заданий: разрешённые шаблоны,
обязательные разделы, минимальное число непустых строк и максимальный балл.

## Использование как библиотеки

Приём сдачи:

```python
from lab1 import InMemorySubmissionRepository, SubmissionIntakeService

repository = InMemorySubmissionRepository()
service = SubmissionIntakeService(repository)

result = service.submit_json(
    '{"submission_id":"s-1","assignment_id":"lab1-python-core",'
    '"student_id":"student-1","submitted_at":"2026-02-10T12:00:00+03:00",'
    '"content":{"text":"text","code":"code"},'
    '"ai_declaration":{"used":false,"tools":[],"details":""}}'
)
print(result.status)  # accepted
```

Анализ:

```python
from lab1.analysis import AnalysisContext, AnalysisService, build_default_registry
from lab1.assignments import AssignmentCatalog
from lab1.config import AnalysisMode, PipelineConfig

catalog = AssignmentCatalog.from_file("data/assignments.json")
assignment = catalog.get("lab1-python-core")
context = AnalysisContext(assignment=assignment, source_name="jsonl")

config = PipelineConfig(mode=AnalysisMode.ML, feature_schema_version="features-v1")
registry = build_default_registry(config)
service = AnalysisService(registry)

reports = service.analyze_all(result.submission, context)
for report in reports:
    print(report.analyzer_id, report.analyzer_version, report.rubric_feedback)
```

## Лабораторная работа 2: анализ сходства

Учебный корпус: 53 размеченные пары и 66 уникальных сдач. В нём есть точные
копии, изменение форматирования, переименование переменных, 5 пар с
`template_only=true`, независимые решения и 3 пары повторных версий одного
студента. Семейства делятся на Train/Test префиксом `family_id`
(`train-*` / `test-*`): 31 пара Train и 22 пары Test. Пересечение по коду и
тексту между split проверяется отдельно.

```bash
# Пересоздать data/corpus.jsonl (seed=20261204)
python scripts/generate_corpus.py

# Сводка корпуса
python -m lab2 summary --corpus data/corpus.jsonl

# Эксперимент: порог на Train, метрики на Test, артефакты и MLflow
python -m lab2 evaluate --corpus data/corpus.jsonl --artifacts artifacts/lab2

# Профилирование 100/1000/5000 пар, 3 повтора
python -m lab2 profile --output artifacts/lab2/profile.json --sizes 100 1000 5000 --repeats 3

# Полная проверка ЛР2
./scripts/verify_lab2.sh
```

Итоговый `score` — это Jaccard 3-грамм. TF-IDF с косинусным сходством
используется как отдельный ML-признак: n-граммы 1–3 по токенам с реальными
идентификаторами. Порог `review_required` выбирается только на Train.

Фактический результат на фиксированном Test (22 пары):

| Метод | Precision | Recall | F1 | FP | FN | Undefined | Review |
|---|---|---|---|---|---|---|---|
| Порог `score >= 1.0` | 1.000 | 1.000 | 1.000 | 0 | 0 | 2 | 16 |
| LogisticRegression | 0.842 | 1.000 | 0.914 | 3 | 0 | 2 | 16 |

Доля неопределённых результатов — 2/22, это пары повторных версий одного
студента. 16 пар отправлены на ручной разбор (`review_required`). Три ошибки
модели — ложные срабатывания на общем шаблоне/boilerplate (`TPL-04`, `TPL-05`)
и на независимом решении (`IND-05`). Это учебный корпус, поэтому метрики не
являются оценкой на реальных студентах. Подробности, профиль и ограничения —
в `REPORT_LAB2.md`.

MLflow хранит параметры, метрики, разбиение и ошибки в SQLite
`artifacts/lab2/mlflow.db` (локальный backend, без сервера). Если MLflow не
установлен, `create_tracker` переходит на локальный JSON-fallback в
`artifacts/lab2/local_runs`. Воспроизводимый `summary.json` отделён от
метаданных запуска `run_meta.json`; сырые замеры профиля лежат в
`artifacts/lab2/profile.json`. Оба файла исключены из Git.

## Лабораторная работа 3: исполнитель, SQLite и FastAPI

Реализация находится в `src/lab3/`. Основные решения:

- постановка job отделена от выполнения: `AnalysisJobService` пишет job в
  хранилище и кладёт id в `asyncio.Queue`; worker-корутины выполняют job;
- одновременно работают не более `concurrency_limit` job, очередь ожидания
  ограничена `queue_limit`; при переполнении — `queue_full` и HTTP 429,
  исходная сдача остаётся в БД;
- восстановленный `queued`-backlog планируется bounded-планировщиком: в
  `asyncio.Queue` одновременно не более `queue_limit` id, остальные ждут в
  `_backlog` без создания задач и попадают в очередь по мере освобождения
  мест; `start()` возвращает число реально принятых планировщиком job;
- синхронный `analyze` из ЛР1 вызывается в `ThreadPoolExecutor`, поэтому
  event loop не блокируется; для CPU-нагрузки замеры показывают преимущество
  процессов (см. `REPORT_LAB3.md`);
- тайм-аут даёт `timed_out`/`analysis_timeout`, отмена — `cancelled`;
  `CancelledError` не проглатывается;
- ошибки адаптера разделены: `adapter_error`, `model_unavailable`,
  `invalid_model_response`, `analyzer_not_found`;
- успешные результаты собираются по политике **collect-errors**: один
  провал не отменяет остальные job;
- SQLite хранит `submissions`, `analysis_jobs`, `analysis_reports`; запись
  отчёта и статуса `succeeded` идёт одной транзакцией, есть trigger,
  запрещающий `succeeded` без отчёта;
- `idempotency_key` уникален: повтор с теми же `submission_hash`,
  `analyzer_id`, `config_hash` возвращает тот же job, другая нагрузка — 409;
- после рестарта `queued` job восстанавливаются (весь backlog дренируется
  без ручного рестарта), `running` помечаются `failed/interrupted`, история
  сохраняется;
- `mlflow_run_id`: по умолчанию `local://...` — локальный JSON fallback,
  это **не** MLflow run; при `LAB3_USE_MLFLOW=1`/`use_mlflow=True`
  `MlflowRunRecorder` создаёт настоящие `mlflow://<run_id>` через
  `MlflowClient.create_run/set_terminated` с явным `run_id`, поэтому
  параллельные job и завершение в обратном порядке не смешиваются;
- API: `POST /submissions`, `POST /submissions/{id}/analysis`,
  `GET /jobs/{id}`, `GET /submissions/{id}/reports`,
  `POST /jobs/{id}/cancel`; успешная постановка — 202;
- учебный auth: opaque-токены из `data/auth.json`; student видит свою сдачу,
  teacher — только своё задание; чужие объекты отдают 404, токены не попадают
  в ответы.

Минимальные команды проверки:

```bash
# 20 job с лимитом 3, очередь, отмена, timeout, ошибки адаптера
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q tests/test_lab3_stage_a.py

# SQLite, rollback, idempotency, рестарт, bounded recovery, CLI
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q tests/test_lab3_stage_b.py

# HTTP: свой/чужой отчёт, teacher другого задания, 202/409/429, свежие адаптеры
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q tests/test_lab3_http.py

# MLflow с явным run_id (интеграционный тест)
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q tests/test_lab3_runs.py

# Замеры, включая failure-injection для CPU errors
.venv/bin/python -m pytest -p no:cacheprovider -o addopts="" -q tests/test_lab3_measurements.py
.venv/bin/python -m lab3 benchmark --jobs 20 --delay 0.05 --repeats 3 \
  --output artifacts/lab3/measurements.json
```

### Демонстрация на защите

**Отмена во время обработки.** Запустить job через
`POST /submissions/{id}/analysis` (или CLI `analyze`), затем
`POST /jobs/{job_id}/cancel`. Исполнитель вызывает `task.cancel()` и
`adapter.request_cancel()`, job переходит в `cancelled`, `CancelledError`
пробрасывается, а не глотается. После `GET /jobs/{id}` виден терминальный
статус.

**Отчёт после рестарта.** Остановить процесс, запустить снова с тем же
`--db`/`LAB3_DB_PATH`; `python -m lab3 report --submission-id ...` или
`GET /submissions/{id}/reports` читает отчёт из SQLite. Оригинальная сдача не
перезаписывается.

### Ограничения ЛР3

- SQLite-хранилище рассчитано на один процесс; конкурентная запись из
  нескольких процессов и durable-очередь не входят в основной уровень.
- `ThreadPoolExecutor` не может принудительно убить поток, который не
  проверяет cancel-event; тестовый и модельный адаптеры проверяют его.
  CPU-нагрузку следует выносить в процессы (замерено).
- Повторы временных ошибок не реализованы: это ЛР4.
- Углублённый уровень (кеш, batch-throughput, гонка idempotency на уровне
  БД) не выполнялся.
- По умолчанию `mlflow_run_id` — локальный JSON fallback (`local://`), не
  MLflow run; настоящий MLflow включается `use_mlflow=True` /
  `LAB3_USE_MLFLOW=1`.

## Проверка выполненной работы

Все проверки одной командой (тесты, покрытие, импорт корпуса, обработка
ошибок и запись manifest):

```bash
./scripts/verify.sh
```

Скрипт использует `.venv/bin/python`, если окружение уже создано. Фактический
результат после исправлений: `234 passed`, покрытие **только ЛР1** `100%`
(`TOTAL 841 ... 100%`), затем `All checks passed.` В `pyproject.toml` задан
порог `fail_under = 100` для `source_pkgs = ["lab1"]`. Отдельный запуск
`.venv/bin/python -m pytest --cov=src --cov-report=term-missing` даёт
фактическое покрытие всего `src` **91.78%** и exit code 1 из-за того же
порога; конфигурация покрытия не подгонялась.

Если скрипт запускается впервые, установите зависимости через `uv` (в
проверенном `.venv` нет `pip`):

```bash
uv pip install --python .venv/bin/python -e ".[dev,mlops]"
```

Команды `python -m lab1 ...`, `lab1 ...`, `python -m lab3 ...` работают из
`.venv` (или после установки пакета в нужный Python >=3.11). Системный
`python3` — 3.8.10 — не поддерживается. Используйте `.venv/bin/python`.

### Проверка функционала варианта AI и MLOps

Отдельная демонстрация по требованиям PDF (использует только публичный API и
реальные файлы из `data/`):

```bash
.venv/bin/python scripts/demo_ai_mlops.py
```

Ожидаемый результат: `All checks passed: 62.` Скрипт последовательно
показывает:

| Блок PDF | Что проверяется в выводе |
|---|---|
| Приём и валидация | accepted, duplicate без роста репозитория, conflict без перезаписи, ошибки `submitted_at` / `student_id` / неизвестного поля, повреждённый JSON, неизменность входа |
| Импорт корпуса и manifest | ошибки не останавливают импорт; manifest содержит только 3 принятые записи, SHA-256 и `processing_version`; `--corpus` пишет 3 записи с `label=null` и пустыми `features` |
| Разделение данных | `text`/`code` отдельно, `features` пусты, `label=None`, запрет использовать `ai_declaration` как метку |
| Два источника | JSONL и in-memory отдают одинаковые сдачи; файл закрывается после `with`, при ошибке и досрочном выходе |
| Контракт анализаторов | `analyzer_id`/`analyzer_version`, `score=null` у `LengthAnalyzer`, `similarity=1.0` у `TemplateAnalyzer`, `evidence` в границах исходных строк |
| Реестр и третий анализатор | сервис выбирает анализаторы только через реестр, без `isinstance`; новый анализатор подключается регистрацией; ошибки анализатора оборачиваются |
| ML/LLM | детерминированный baseline, `config_hash`, `features-v1` для ML и `prompt-v1` для LLM, обязательность версии в конфигурации |
| Интерфейсы входа/feedback | `LocalInputPreparer` разделяет текст, код и признаки; `ai_declaration` не попадает в признаки и prompt |
| Неизменность при анализе | `AnalysisService` не меняет `Submission` и `Assignment` |

Команды CLI для показа на защите:

```bash
# успешный импорт: accepted=3, duplicate=0, errors=0
python -m lab1 import data/submissions.jsonl

# конфликтный файл: accepted=1, duplicate=1, errors=6
python -m lab1 import data/invalid_submissions.jsonl

# manifest с хешами и версией обработки
python -m lab1 import data/submissions.jsonl \
  --manifest build/manifest.json \
  --processing-version lab1-v1 \
  --manifest-version 1.0

# корпус принятых сдач: 3 записи, label=null, features={}
python -m lab1 import data/submissions.jsonl \
  --corpus build/corpus.jsonl \
  --processing-version lab1-v1
```

## Тесты

```bash
python -m pytest -v
python -m pytest -v --cov --cov-report=term-missing
```

Покрываются: валидный импорт, повреждённый JSON, неверные типы, дубликаты,
конфликты, ошибка анализатора, освобождение ресурсов, диапазоны `evidence`,
неизменность входных объектов, контракты обоих источников и обоих
анализаторов, регистрация третьего анализатора без изменения сервиса,
граничные случаи реестра/конфигурации/отчётов и сквозные сценарии на
реальных файлах `data/*.jsonl`.

## Архитектурные границы

- Доменный слой (`models.py`, `parser.py`, `repository.py`, `intake.py`,
  `analysis/`) не читает `stdin`, не обращается к HTTP и не зависит от CLI.
- Чтение файла выполняет `JsonlImporter`; вывод — `cli.py`.
- Контейнер зависимостей — аргументы конструкторов, а не глобальные
  изменяемые переменные.
- Метаклассы и дескрипторы в проекте не реализуются.
- `ai_declaration` не используется как метка происхождения текста; в
  `CorpusRecord` поле `label` равно `None`.

## Известные ограничения ЛР1–ЛР2

- Репозиторий ЛР1 in-memory: данные не сохраняются между запусками (в ЛР3
  используется SQLite).
- HTTP-интерфейс появился в ЛР3 (`src/lab3/api.py`); в ЛР1–ЛР2 его нет.
- `TemplateAnalyzer` выполняет только точное сравнение строк.
- `ModelStubAnalyzer` не вызывает реальную ML/LLM-модель и возвращает
  детерминированный baseline.
- `AIDeclarationAnalyzer` проверяет непустоту декларации, но не оценивает её
  достоверность.
- Manifest включает только уникальные принятые записи.

Подробности ЛР1 — в `REPORT.md`, ЛР2 — в `REPORT_LAB2.md`, ЛР3 — в
`REPORT_LAB3.md`. Техническое описание — в `CODE_EXPLANATION.md`. Вопросы к
защите — в `STUDY_GUIDE.md`.
