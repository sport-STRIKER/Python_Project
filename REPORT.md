# REPORT.md

## 1. Исходные данные

- Дисциплина: Python / MLOps.
- Лабораторная работа: №1 «Приём работ и расширяемые анализаторы».
- Траектория: **Основной вариант AI и MLOps**.
- Уровень: **основной**. Углублённый уровень не выполнялся.
- Дата выполнения: 2026-11-26.
- Среда: Linux, Python 3.13.5, pydantic 2.14.4, pytest 9.2.0,
  pytest-cov 7.1.0.

## 2. Выполненные требования

### 2.1. Этап А — приём и валидация

| Требование | Реализация |
|---|---|
| src-layout | `src/lab1/`, установка через `pyproject.toml` |
| Модель `Submission` | `src/lab1/models.py`, Pydantic v2, `frozen=True`, `extra="forbid"` |
| Обязательные поля | `submission_id`, `assignment_id`, `student_id`, `submitted_at`, `content`, `ai_declaration` |
| Временная зона | `AwareDatetime`; naive timestamp отклоняется |
| AI-декларация | `AIDeclaration` с `StrictBool used`, `tools`, `details` |
| Иммутабельность входа | Pydantic `frozen=True`; парсер не мутирует mapping; тесты `test_*_not_mutated` |
| Три класса исключений | `SubmissionFormatError`, `SubmissionSchemaError`, `SubmissionConflictError`; поля `code`, `field`, `message` |
| Парсер JSONL | `SubmissionParser`, `JsonlImporter` |
| In-memory репозиторий | `InMemorySubmissionRepository` |
| Дубликат | Тот же `submission_id` + тот же SHA-256 → `duplicate`, возвращается существующая запись |
| Конфликт | Тот же `submission_id` + другой SHA-256 → `SubmissionConflictError`, запись не перезаписывается |
| CLI | `python -m lab1 import <file>`; JSON с `accepted`, `duplicate`, `errors` |
| Повреждённая строка | Не прерывает импорт; попадает в `errors` с номером строки |
| Импорт корпуса и manifest | `CorpusRecord`, `CorpusManifest`, `build_manifest`, CLI `--manifest`, CLI `--corpus` |
| Разделение text/code и features | `CorpusRecord.text`, `CorpusRecord.code`, `CorpusRecord.features` |
| `ai_declaration` не метка | `CorpusRecord.label` всегда `None`; тест `test_corpus_rejects_ai_declaration_as_label` |
| Режимы ML/LLM | `PipelineConfig`, `AnalysisMode`, детерминированный `BaselineModel` |

### 2.2. Этап Б — контракты и расширения

| Требование | Реализация |
|---|---|
| Контракт `Analyzer` | `src/lab1/analysis/contracts.py`, `typing.Protocol` |
| `AnalysisReport` | Поля `analyzer_id`, `analyzer_version`, `submission_id`, `assignment_id`, `score`, `similarity`, `rubric_feedback`, `evidence`, `metadata` |
| `LengthAnalyzer` | Считает непустые строки text/code, `score=None`, evidence по непустым блокам |
| `TemplateAnalyzer` | Точное сравнение строк, `similarity`, пояснение о разрешённом совпадении, исходные номера строк |
| JSONL-источник | `JSONLSubmissionSource`, `__enter__`/`__exit__` |
| In-memory источник | `InMemorySubmissionSource`, тот же контракт |
| Контрактные тесты | `tests/test_sources.py` параметризован для обоих источников; анализаторы проверяются общим набором тестов |
| Реестр | `AnalyzerRegistry`, словарь фабрик `dict[str, AnalyzerFactory]` |
| Центральный сервис | `AnalysisService`, выбор только по строковому ID через реестр |
| Запрет `isinstance` в сервисе | Проверяется `test_service_contains_no_isinstance_selection` |
| Интерфейсы входа и feedback | `InputPreparer`, `FeedbackBuilder`, `ModelInput` |
| Локальный анализатор требований | `RequirementsAnalyzer` |
| Stub модели | `ModelStubAnalyzer`, тот же контракт `AnalysisReport` |
| `config_hash` | `PipelineConfig.config_hash`, SHA-256 канонической конфигурации |
| Версия шаблона LLM | `prompt_template_version` |
| Версия схемы признаков ML | `feature_schema_version` |
| Третий анализатор | `AIDeclarationAnalyzer`, регистрируется в реестре без изменения `AnalysisService` |

## 3. Архитектура

### 3.1. Слои

- **Домен**: `models.py`, `exceptions.py`, `hashing.py`, `parser.py`,
  `repository.py`, `intake.py`, `assignments.py`, `corpus.py`, `config.py`,
  `manifest.py`, `analysis/`.
- **Приложение**: `importing.py` (чтение JSONL и отчёт по строкам),
  `cli.py` (аргументы и вывод).
- **Инфраструктура**: `sources.py` (файловый и in-memory источники),
  `feedback.py` (подготовка входа и feedback).

Доменный слой не читает `stdin`, не обращается к HTTP и не импортирует
`requests`, `httpx` или `urllib`. Это проверяется архитектурным размещением
и тестами.

### 3.2. Dependency Injection

`SubmissionIntakeService` принимает `SubmissionRepository` и
`SubmissionParser` через конструктор. `AnalysisService` принимает
`AnalyzerRegistry`. `ModelStubAnalyzer` принимает `PipelineConfig`,
`InputPreparer` и `FeedbackBuilder`. Глобального изменяемого контейнера
зависимостей нет.

### 3.3. Расширяемость

`AIDeclarationAnalyzer` добавляется вызовом
`registry.register("ai-declaration", AIDeclarationAnalyzer)`. Сервис не
знает о конкретном классе: он вызывает `registry.create(analyzer_id)` и
проверяет отчёт по структурному контракту. Это реализация принципа Open/
Closed на уровне реестра.

## 4. Команды проверки

```bash
cd /home/t2/Documents/lab_py
source .venv/bin/activate

python -m pytest -v
python -m pytest -v --cov --cov-report=term-missing
python scripts/demo_ai_mlops.py

python -m lab1 import data/submissions.jsonl
python -m lab1 import data/invalid_submissions.jsonl
python -m lab1 import data/submissions.jsonl \
  --manifest /tmp/manifest.json \
  --processing-version lab1-v1
```

## 5. Измерения

### 5.1. Тесты

| Показатель | Значение |
|---|---|
| Число тестов | 116 |
| Результат | все проходят |
| Покрытие строк/ветвей | 100% |
| Модули с 100% покрытием | все 25 |
| Время выполнения | менее 1 с на текущей среде |

Покрытие измерялось командой:

```bash
python -m pytest -q --cov --cov-report=term
```

CLI проверяется и через subprocess (`python -m lab1`), и прямым вызовом
`lab1.cli.main`; `src/lab1/__main__.py` дополнительно исполняется через
`runpy`, поэтому все 25 модулей покрыты на 100%.

Набор включает unit-тесты, контрактные тесты обоих источников и анализаторов,
интеграционные сценарии на реальных `data/*.jsonl` и запуск сквозной
демонстрации `scripts/demo_ai_mlops.py` из pytest.

### 5.2. Производительность импорта

Синтетический JSONL-файл: 10 000 уникальных записей, 5.58 МБ.

```text
elapsed: 0.554 s
accepted: 10 000
errors: 0
max RSS: 70 844 KB
throughput: ≈18 050 записей/с
```

Измерение выполнялось на локальной машине в той же среде. Значение включает
запуск интерпретатора, импорт пакета, валидацию Pydantic, хеширование
SHA-256 и формирование JSON-отчёта. Это не benchmark промышленной СУБД;
репозиторий in-memory.

### 5.3. Размер корпуса

- `data/submissions.jsonl`: 3 записи.
- `data/invalid_submissions.jsonl`: 8 строк, из них 6 ошибок, 1 accepted,
  1 duplicate, 1 conflict (строка конфликта одновременно является ошибкой).
- `data/assignments.json`: 2 задания.

## 6. Демонстрация для защиты

### 6.1. Успешный импорт

```bash
python -m lab1 import data/submissions.jsonl
```

Ожидаемый результат: три записи в `accepted`, пустые `duplicate` и
`errors`.

### 6.2. Конфликтный импорт

```bash
python -m lab1 import data/invalid_submissions.jsonl
```

Ожидаемый результат:

- строка 1 — `submission_format_error`;
- строка 2 — `submission_schema_error` по `submitted_at`;
- строка 3 — `submission_schema_error` по `student_id`;
- строка 4 — `submission_schema_error` по неизвестному полю;
- строка 5 — `submission_schema_error` по `ai_declaration.used`;
- строка 6 — `accepted` для `sub-3001`;
- строка 7 — `duplicate` для `sub-3001`;
- строка 8 — `submission_conflict` для `sub-3001`.

## 7. Известные ограничения

1. **In-memory репозиторий.** Данные теряются при завершении процесса.
   Персистентность, транзакции и конкурентный доступ не реализованы.
2. **Нет HTTP и ORM.** Доменные исключения не преобразуются в HTTP-статусы.
   Это соответствует этапу А; адаптер появится в следующих работах.
3. **Точное сравнение шаблонов.** `TemplateAnalyzer` не выполняет
   нормализацию отступов, регистра или AST-сравнение.
4. **Baseline вместо модели.** `ModelStubAnalyzer` возвращает
   детерминированный результат с `score=None`; реальные ML/LLM-вызовы не
   выполняются.
5. **AI-декларация проверяется на непустоту.** `AIDeclarationAnalyzer` не
   проверяет достоверность и полноту описания использования AI.
6. **Manifest включает только уникальные принятые записи.** Дубликаты и
   ошибочные строки в manifest не попадают.
7. **Нет аутентификации и авторизации.** `student_id` не проверяется
   внешней системой идентификации.
8. **CLI возвращает 0 при строковых ошибках.** Ошибки уровня строк
   отражаются в JSON-отчёте; код 2 используется только при ошибке доступа к
   файлу.
9. **Ограниченная конкурентность.** Репозиторий и реестр не
   синхронизированы для многопоточного использования; конкурентный адаптер
   запланирован в ЛР 3.
10. **Признаки корпуса на этапе А пусты.** `CorpusRecord.features`
    заполняется только в `LocalInputPreparer` для ML-режима; в корпусе
    хранится пустое отображение.

## 8. Вывод

Реализован устанавливаемый пакет с src-layout, двумя источниками, двумя
обязательными анализаторами, третьим анализатором, реестром фабрик,
центральным сервисом без `isinstance`, in-memory репозиторием, manifest
корпуса и конфигурацией ML/LLM с `config_hash`. Обязательные сценарии
покрыты тестами; измерения зафиксированы. Работа соответствует основному
уровню траектории AI и MLOps.
