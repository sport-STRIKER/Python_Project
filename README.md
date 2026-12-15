# ЛР4 · release-1.0 · AI и MLOps, основной уровень

Запускайте команды из корня, где лежит pyproject.toml. README.md описывает предыдущие работы. Исходные данные синтетические. Для ЛР4 нужен отдельный каталог состояния. Не направляйте сервис на БД ЛР3.

## Первый запуск на Linux

Проверяемая конфигурация — CPython 3.12 x86-64. Для установки нужны доступ к пакетам и примерно 1 ГБ свободного места. Для работы локальных анализаторов после установки интернет не требуется.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab4.txt
python -m pip install --no-deps -e '.[dev,mlops]'
python -m pip check
python -m pytest
python -m lab4.demo --init
python -m uvicorn lab4.api:factory --factory --workers 1 --no-access-log
```

Инициализация создаёт .lab4-auth.json с правами 0600 и случайными ключами. Повторная инициализация защищена от перезаписи. Этот файл не передают вместе с решением. Один локальный оператор имитирует четырёх участников. Исходный data/auth.json содержит учебные фикстуры ЛР3, фабрика ЛР4 его не читает.

Во втором терминале из того же каталога выполните

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8000/live
curl -fsS http://127.0.0.1:8000/ready
python -m lab4.demo
python -m lab4.demo --analyzer pair-ml
```

Демо отправит работу с AI-декларацией, дождётся результата, прочитает его от имени преподавателя и проверит запрет для второго студента. Изучите evidence и AI-декларацию. Введите вручную no_issue, needs_clarification или policy_violation, затем объяснение. Для последнего варианта пустое объяснение даст 422. В конце программа запрашивает студенческую обратную связь и сводку преподавателя. Каждый запуск создаёт новую сдачу. Остановить сервер можно Ctrl+C.

## Compose и отдельный сервер MLflow

Остановите локальный API и освободите порты 5000/8000. Сначала создайте .lab4-auth.json предыдущей командой, если файла ещё нет. Для первичной сборки нужны сеть и Docker Compose v2 с поддержкой --wait.

```bash
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:5000/health
curl -fsS http://127.0.0.1:8000/ready
python -m lab4.demo
docker compose logs --tail 30 api
docker compose down
```

API и MLflow запускаются в разных контейнерах. Том jobs хранит /state/jobs.db, том tracking хранит /state/mlflow.db и каталог /state/artifacts. Обычный down сохраняет тома. После сборки используйте up -d --no-build --pull never --wait. Откройте http://127.0.0.1:5000 и найдите эксперимент lab3-jobs по job_id. В report.json оставлены метаданные и сходство. Цитаты и текст работы остаются в БД API. MLflow доступен локальным пользователям без авторизации.

Эквивалент без Docker в отдельном терминале

```bash
python3.12 -m venv .venv-mlflow
.venv-mlflow/bin/python -m pip install -r requirements-mlflow.txt
mkdir -p state/tracking
MLFLOW_DISABLE_TELEMETRY=true .venv-mlflow/bin/mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri "sqlite:///$PWD/state/tracking/mlflow.db" --serve-artifacts \
  --artifacts-destination "$PWD/state/tracking/artifacts"
```

Запустите API с активным .venv и переменной MLFLOW_TRACKING_URI=http://127.0.0.1:5000. Без неё используется локальный JSON-recorder. LAB4_STATE задаёт каталог состояния (по умолчанию state), LAB4_AUTH задаёт файл ключей. Сохраняйте URI и пути между перезапусками. Не меняйте версию модели в процессе восстановления.

## Анализаторы и границы доверия

* model-stub проверяет наличие первой функции верхнего уровня, включая async def. Версия ast-v1. Контроль синтаксиса использует AST и compile без исполнения. Рубрика function-v1 проверяет только наличие определения.
* pair-ml применим к lab2-similarity. Сравнивает код с единственным синтетическим lab2-F01-exact. Схема признаков из lab2.pairs, коэффициенты и порядок из artifacts/lab2/experiment.json. TF-IDF строится по train из data/corpus.jsonl. Обе контрольные суммы SHA-256 закреплены в src/lab4/model.py. Порог 0.5, seed 20261204. При неопределённом сходстве similarity пустое. Ни один результат не служит санкцией.
* model-external доступен только при заданных MODEL_URL (полный HTTPS URL Chat Completions), MODEL_NAME (версия модели) и при необходимости MODEL_KEY из окружения. После настройки перезапустите API и выполните python -m lab4.demo --analyzer model-external. Это передаёт text и code внешнему сервису. Используйте только синтетические данные. Ключ используется транспортом в заголовке. В сообщениях нет ключей, ролей пользователей, AI-декларации или инструментов. Модель предлагает только цитату. Сервер сверяет критерий, поле, первую строку определения и точный текст с исходником. Пустые основания дают insufficient_evidence. Внешний провайдер не требуется для тестов.

## Контракты HTTP и данные

В /docs укажите Authorization со схемой Bearer через HTTP-клиент для защищённых запросов. Пример ручной проверки сводки преподавателя первого задания после демо

```bash
teacher=$(python -c 'import json; print(next(k for k,v in json.load(open(".lab4-auth.json"))["tokens"].items() if v["subject_id"]=="demo-teacher"))')
curl -fsS -H "Authorization: Bearer $teacher" http://127.0.0.1:8000/summary
unset teacher
```

| Метод и путь | Правило |
|---|---|
| POST /submissions | Студент. Формат первой записи data/submissions.jsonl, student_id задаёт сервер |
| POST /submissions/{sid}/analysis | Владелец или преподаватель задания. Поля analyzer_id, idempotency_key и необязательный timeout_s |
| GET /jobs/{id}, POST /jobs/{id}/cancel | Те же права. При повторной отправке используйте исходный ключ и неизменное тело |
| GET /submissions/{sid}/reports | Канонические отчёты. report_id находится в metadata |
| GET /reports/{report_id} | Преподаватель видит декларацию и историю. Студент видит свой отчёт, исходы и даты без rationale и teacher_id |
| POST /reports/{report_id}/decisions | Только преподаватель задания. Тело содержит outcome и rationale. Идентичность берётся из токена |
| GET /jobs/{id}/events, GET /summary | Журнал и агрегаты в пределах задания преподавателя |
| GET /live, GET /ready | Жизнеспособность процесса и доступность чтения SQLite с запущенным исполнителем. Внешние зависимости сюда не входят |

SQLite в режиме WAL. submissions(submission_id PK, payload_json с AI-декларацией, content_hash, student_id, assignment_id) → analysis_jobs(job_id PK, submission_id FK, idempotency_key UNIQUE, config_hash, status, версии, mlflow_run_id) → analysis_reports(report_id PK, job_id UNIQUE FK, report_json). Отчёт связан с 0..N decisions(decision_id PK, report_id FK, teacher_id, outcome, rationale, created_at). Порядок решений задаёт rowid. Для job хранится 0..N событий events(seq PK, job_id FK, attempt_no, status, duration_ms, error_code, analyzer_version, at). correlation_id равен job_id. Поле attempt_no в jobs нумерует постановки ЛР3, в events — вызовы внутри одной постановки.

## Отказы и восстановление

Штатный путь queued → running → succeeded. Последнее означает сохранённый отчёт, в том числе с ручным разбором. Отмена даёт cancelled, общий дедлайн даёт timed_out, сбой исполнения может дать failed. Эти терминальные состояния не переигрываются. Штатная остановка использует отмену ЛР3. Для имитации аварии тест завершает дочерний процесс через os._exit(72).

| Событие | Что произойдёт |
|---|---|
| Неверная схема / неизвестное задание | HTTP 422 или 400 до создания job |
| Ошибка Python, больше 12000 символов text + code, неверные JSON, схема, evidence или артефакт | Одна попытка, review_required и processing_error. Для длинного текста нет вызова провайдера |
| Сеть, тайм-аут транспорта, 408, 429, 5xx | До MAX_ATTEMPTS включительно (1–10, обычно 3). Задержки 0.1 × 2^(n−1) + U[0,0.05] с. После исчерпания ручной разбор |
| Авария до commit | startup оставляет queued в очереди, возвращает running в queued. Предыдущие попытки учитываются. Сохранённая причина review не вызывает новый анализ. При исчерпании лимита после crash — interrupted_limit |
| Авария после commit до ack | Найденный succeeded получает ack с recovered_commit. Повторной оценки нет. Одна транзакция ЛР3 и UNIQUE(job_id) защищают отчёт |
| Недоступен трекер | Запись в SQLite сохраняется при ошибке recorder. Возможен пропуск эксперимента. При смене config_hash незавершённый job получает failed |

Длительность в сводке — сумма измеренных вызовов, без очереди, backoff и незавершённых интервалов. Повторы считаются по started сверх первой попытки каждого job. Для поиска причины сопоставьте job_id и error_code в events или JSON-логах. Повтор удалённого вызова возможен, повторная выдача канонического отчёта не создаёт второй записи.

## Проверки из активного .venv

```bash
python -m pytest
python -m pytest -s tests/test_lab4_release.py -k crash
python -m pytest tests/test_lab4_release.py -k 'injection or invalid or permanent or transient or provider'
python -m pytest tests/test_lab4_release.py -k 'acl or mlflow or tracking or readiness'
python -m lab4.model
```

Сырые протоколы находятся в verification/. Ограничения и форма независимого запуска приведены в REPORT_LAB4.md.
