# REST API

[Документация](README.md) · [English](../en/api.md)

API — общий вход для CLI, UI и скриптов. Запустите стенд по [быстрому старту](quickstart.md)
в Docker или нативно.
[Swagger UI](http://127.0.0.1:8000/v1/docs) и
[OpenAPI](http://127.0.0.1:8000/v1/openapi.json) описывают контракт установленной версии.
Авторизации нет; по умолчанию сервер слушает `127.0.0.1:8000`.

## Проверка и запуск

Конфигурация передаётся **YAML-строкой**, не путём на машине клиента.
Пример требует `curl` и `jq`; проверяет сценарий без запуска эксперимента:

```sh
jq -n --rawfile s configs/scenarios/nfcorpus_vector.yaml \
  '{scenario: $s, dry_run: true}' | \
  curl -sS http://127.0.0.1:8000/v1/runs \
    -H 'Content-Type: application/json' --data-binary @-
```

`dry_run: true` отвечает синхронно: 200 с планом или 422 с проблемами.
Без dry-run успешная постановка возвращает 202 и ID, по которому читаются состояние,
прогресс и результат. При первом обращении к HF проверка может скачать датасет.

Сборка аналогична: `POST /v1/builds`, поле `profile` вместо `scenario`.
Обычная сборка пересоздаёт целевые коллекции; dry-run этого не делает.
У сборки ответ 200 подтверждает корректность входных данных, но не доступность Qdrant:
проверьте `targets[].reachable` в отчёте. Проверка прогона требует доступный готовый индекс.
На стенде выполняется одна задача за раз, остальные ждут в очереди.

## Основные маршруты

Все пути ниже начинаются с `/v1`.

| Метод и путь | Назначение |
|---|---|
| `GET /stand`, `/indexes`, `/datasets` | Стенд, коллекции и доступные датасеты |
| `GET /meta/scenario`, `/meta/index-profile` | JSON Schema, defaults, реализованные возможности |
| `GET/POST /scenarios`, `/index-profiles` | Список и создание библиотечных файлов |
| `GET/PUT/DELETE /scenarios/{id}`, `/index-profiles/{id}` | Чтение, правка и удаление файла |
| `POST /runs`, `/builds` | Проверка или постановка задачи |
| `GET /tasks` | Текущая задача и очередь |
| `GET /runs`, `/builds` | Реестр с фильтрами и пагинацией |
| `GET /runs/{id}`, `/builds/{id}` | Состояние и прогресс |
| `POST /runs/{id}/cancel`, `/builds/{id}/cancel` | Отмена |
| `GET /runs/{id}/log`, `/builds/{id}/log` | Лог с параметром `offset` |
| `GET /runs/compare?ids=a,b` | Сравнение 2–6 прогонов |
| `GET /runs/{id}/queries` | Строки запросов |
| `GET /runs/{id}/queries/{qid}` | Деталь запроса |
| `GET /runs/{id}/artifacts` | Список файлов |
| `GET /runs/{id}/artifacts/{name}`, `/runs/{id}/artifacts.zip` | Скачать файл или архив |

Для тяжёлых полей прогона используйте `?include=summary,manifest,scenario`.
Список прогонов поддерживает `state`, `scenario`, `tag`, `sort`, `offset`, `limit`
и другие фильтры из OpenAPI. В per-query доступны `repeat`, `outcome`, `miss_at`,
`min_total_ms`, `q`, `fields`; например `fields=qid,lat_total_ms`.

Библиотека возвращает YAML и `etag`. Изменение отправляется с прочитанной версией;
несовпадение даёт 409 и требует перечитать файл.

## Ошибки

Прикладные ошибки имеют формат `{title, hint, issues}`. У элемента `issues` есть
`code`, `severity`, `path`, `where`, `message`: `path` указывает поле конфигурации,
`where` — место во внешних данных, например строку qrels.
422 означает проблему входных данных; сбой уже запущенной задачи отображается
в её состоянии `failed`, поэтому одного успешного POST недостаточно.

## Настройки сервера

Задаются переменными окружения или `.env` в рабочем каталоге сервера.
Относительные пути считаются от этого каталога. В таблице — значения по умолчанию для нативного запуска;
лаунчер подставляет каталог собранного UI.
При запуске через `./ragglet start` адрес задавайте флагами `--host` и `--port`:
они перекрывают `RAGGLET_HOST` и `RAGGLET_PORT`. В Docker лаунчер разрешает только
локальную привязку; `--port` меняет порт.

| Переменная | По умолчанию |
|---|---|
| `RAGGLET_HOST`, `RAGGLET_PORT` | `127.0.0.1`, `8000` |
| `RAGGLET_QDRANT_ENDPOINTS` | `http://localhost:6333`; несколько адресов через запятую |
| `RAGGLET_REDIS_URL` | `redis://localhost:6379/0`; пустое значение скрывает Redis в UI |
| `RAGGLET_SCENARIOS_DIR` | `configs/scenarios` |
| `RAGGLET_INDEX_PROFILES_DIR` | `configs/indexes` |
| `RAGGLET_ARTIFACTS_DIR`, `RAGGLET_BUILDS_DIR` | `results`, `results/builds` |
| `RAGGLET_DATASET_ROOTS` | `datasets`; несколько каталогов через запятую |
| `RAGGLET_UI_DIR` | Не задан; сервер без статического UI |
| `RAGGLET_PROBE_TIMEOUT_S` | `2`; бюджет проверки сервисов |
| `RAGGLET_CANCEL_GRACE_S` | `10`; ожидание после SIGTERM до SIGKILL |

Адреса Qdrant/Redis здесь нужны для обзора стенда; поиск использует адреса из сценария.
Настройки клиента `--api` и `RAGGLET_API_URL` выбирают сервер, а не конфигурируют его.
В контейнерном режиме произвольные переменные хоста не передаются автоматически:
для дополнительных настроек расширяйте `environment` в Compose.
