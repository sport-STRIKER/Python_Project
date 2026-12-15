# Лабораторные работы 1–2: приём работ и анализ сходства

ЛР1: приём и валидация сдач, in-memory репозиторий, импорт корпуса с
manifest, контракт `Analyzer`, реестр фабрик, центральный сервис анализа,
`LengthAnalyzer`, `TemplateAnalyzer`, `AIDeclarationAnalyzer`, локальный
анализатор требований и детерминированный stub ML/LLM-модели.

ЛР2 (траектория **ML и MLOps**, основной уровень): учебный корпус пар,
потоковое чтение JSONL, token baseline на 3-граммах с Jaccard, TF-IDF с
косинусным сходством, top-k кандидатов, порог `review_required`,
логистическая регрессия, метрики на Test, разбор ошибок, профилирование и
логирование в MLflow. Углублённый уровень не выполнялся.

## Структура проекта

```text
.
├── data/
│   ├── assignments.json
│   ├── corpus.jsonl
│   ├── invalid_submissions.jsonl
│   └── submissions.jsonl
├── materials/                 # PDF-методички
├── artifacts/lab2/            # метрики, разбиение, ошибки, профиль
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
│   └── lab2/                  # ЛР2
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── corpus.py
│       ├── experiment.py
│       ├── generator.py
│       ├── pairs.py
│       ├── profiling.py
│       ├── tfidf.py
│       ├── tokenizer.py
│       └── tracking.py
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
│   └── test_lab2_stage_b.py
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
├── CODE_EXPLANATION.md
└── STUDY_GUIDE.md
```

## Требования

- Python 3.11 или новее (проверено на Python 3.13.5).
- `pip`.
- Сетевой доступ к PyPI для установки зависимостей.

Зависимости ЛР1: `pydantic>=2.7,<3`.

Dev-зависимости: `pytest>=8`, `pytest-cov>=5`, `scikit-learn>=1.4,<2`.

MLOps-дополнение: `mlflow-skinny>=2.14,<4`, `sqlalchemy>=2.0,<3`,
`alembic>=1.13,<2`.

## Установка в чистом окружении

```bash
cd /home/t2/Documents/lab_py

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,mlops]"
```

Если в системе отсутствует `ensurepip` и создание venv завершается ошибкой
`ensurepip is not available`, установите системный пакет `python3-venv`:

```bash
sudo apt install python3.13-venv
```

Либо бутстрапните `pip` только внутри venv:

```bash
python3 -m venv --without-pip .venv
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py
.venv/bin/python -m pip install -e ".[dev,mlops]"
```

Проверка установки:

```bash
python -c "import lab1; print(lab1.__all__[0])"
lab1 --help
```

Если каталог `.venv` уже существует, но файла `.venv/bin/activate` нет
(например, после очистки или неудачного пересоздания), скрипты активации
восстанавливаются без переустановки пакетов:

```bash
python3 -m venv --without-pip .venv
source .venv/bin/activate
```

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

## Проверка выполненной работы

Все проверки одной командой (тесты, покрытие, импорт корпуса, обработка
ошибок и запись manifest):

```bash
./scripts/verify.sh
```

Скрипт использует `.venv/bin/python`, если окружение уже создано. Ожидаемый
результат: `209 passed`, покрытие ЛР1 `100%`, затем `All checks passed.`
В `pyproject.toml` задан порог `fail_under = 100`, поэтому проверка покрытия
падает при его снижении.

Если скрипт запускается впервые, сначала установите зависимости:

```bash
source .venv/bin/activate
python -m pip install -e ".[dev,mlops]"
```

Важно: команды `python -m lab1 ...` и `lab1 ...` работают только из
активированного `.venv` (или после установки пакета в текущий интерпретатор).
Системный `python3` без установки пакета выдаст `No module named lab1`.
Используйте `.venv/bin/python` или активируйте `.venv`.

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

## Известные ограничения

- Репозиторий in-memory: данные не сохраняются между запусками.
- HTTP-интерфейс и ORM отсутствуют.
- `TemplateAnalyzer` выполняет только точное сравнение строк.
- `ModelStubAnalyzer` не вызывает реальную ML/LLM-модель и возвращает
  детерминированный baseline.
- `AIDeclarationAnalyzer` проверяет непустоту декларации, но не оценивает её
  достоверность.
- Manifest включает только уникальные принятые записи.

Подробности — в `REPORT.md`. Техническое описание — в
`CODE_EXPLANATION.md`. Вопросы к защите — в `STUDY_GUIDE.md`.
