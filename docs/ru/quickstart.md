# Быстрый старт

[Документация](README.md) · [English](../en/quickstart.md)

## Запуск в Docker

Нужны Git, Python 3.9+ и Docker. На Linux — Engine 25+ и Compose 2.20.2+.
На macOS — Docker Desktop 4.34+ с включённым
**Settings → Resources → Network → Enable host networking**; после изменения
нажмите **Apply & restart**. Первая сборка и загрузка модели требуют интернета.

```sh
git clone https://github.com/ksilisk/ragglet.git
cd ragglet
./ragglet start --docker --open
```

Лаунчер собирает сервер с UI, запускает Qdrant и Redis и открывает
[интерфейс](http://127.0.0.1:8000). Контейнер выполняет вычисления на CPU.
В Windows запускайте клиент как `py ragglet`; для окружения этого руководства
используйте WSL с Docker.

## Первый прогон

1. На странице стенда нажмите **Собрать NFCorpus**, подтвердите пересоздание коллекции
   и дождитесь завершения сборки.
2. Откройте **nfcorpus_vector**, нажмите **Запустить**.
3. После завершения смотрите вкладки **Обзор**, **Качество** и **Запросы**.
   Успешный прогон имеет статус «Готово» и заполненную сводку метрик.

То же через CLI:

```sh
./ragglet build nfcorpus --dry-run
./ragglet build nfcorpus
./ragglet run nfcorpus_vector --dry-run
./ragglet run nfcorpus_vector
./ragglet runs list
```

`build` пересоздаёт целевые коллекции. `--dry-run` проверяет входные данные
без загрузки моделей и пересоздания коллекций. При первом обращении к HF
проверка может скачать датасет. Примеры работают без ключей провайдеров.

## Два индекса, четыре сценария

| Индекс | Сценарии | Что сравниваем |
|---|---|---|
| `nfcorpus` | `nfcorpus_vector`, `nfcorpus_hybrid` | Векторный поиск и vector + BM25 с RRF |
| `scifact` | `scifact_vector`, `scifact_rerank` | Векторный поиск и тот же поиск с cross-encoder |

NFCorpus — поиск публикаций по вопросам о питании и здоровье; SciFact — поиск
научных свидетельств для проверки утверждений. Оба датасета англоязычные и загружаются
с Hugging Face. Используется весь `test` split: 323 запроса NFCorpus и 300 SciFact.
Индексы используют `all-MiniLM-L6-v2`, чанки 800 символов с перекрытием 120
и отдельные коллекции. Для реранкинга дополнительно загружается
`cross-encoder/ms-marco-MiniLM-L-6-v2`.

После первого прогона NFCorpus запустите второй сценарий. Для SciFact сначала соберите индекс:

```sh
./ragglet run nfcorpus_hybrid
./ragglet build scifact
./ragglet run scifact_vector
./ragglet run scifact_rerank
```

В разделе **Прогоны** выберите два сценария одного датасета и нажмите **Сравнить**.
Смотрите nDCG@10, Recall@10, MRR@10 и p95 задержки. Каждый сценарий выполняет два повтора
с одним запросом за раз; больший результат качества не гарантирован.
Сравнивайте качество только внутри пары одного датасета.

Стенд после выполнения сценариев: состояние сервисов, очередь и история задач.

![Стенд Ragglet с завершёнными прогонами NFCorpus и SciFact](../assets/screenshots/ru/stand.jpg)

Результаты группируются по `run.artifacts_group`:
`results/nfcorpus_vector/<id>/`, `results/nfcorpus_hybrid/<id>/`,
`results/scifact_vector/<id>/`, `results/scifact_rerank/<id>/`.
Повторный запуск создаёт новый каталог прогона.

## Нативный запуск

Если Docker-стенд уже запущен, сначала выполните `./ragglet stop --services`.
Повторный `start` использует отвечающий сервер и не переключает режим.

Для вычислений на ускорителе хоста нужны Python 3.12+, uv, Node.js 22+ и Docker
для локальных Qdrant и Redis:

```sh
./ragglet start --open
```

Лаунчер готовит `.venv` по `uv.lock`, собирает UI и запускает сервер в фоне.
Без uv возможна установка через Python 3.12+, но версии зависимостей не фиксируются.
При отсутствии Node.js или ошибке сборки UI API продолжает работать.
Использованное устройство записывается в манифест результата.

## Управление стендом

```sh
./ragglet status
./ragglet queue
./ragglet stop
./ragglet stop --services
```

`stop` останавливает сервер, `stop --services` — также его локальные сервисы.
При наличии задач клиент запрашивает подтверждение остановки.
Индексы, результаты и кэш модели сохраняются.

В Docker `configs/` и `results/` доступны серверу на запись, `datasets/` — на чтение.
Индексы, Redis и кэш Hugging Face хранятся в томах. На Linux лаунчер передаёт UID/GID
пользователя. При нативном запуске логи лежат в `results/server.log`,
`results/env.log` и `results/web.log`.

Свои Qdrant и Redis: запустите сервер с `--no-services`, укажите адреса в профиле
и сценарии. Для отображения сервисов в UI задайте `RAGGLET_QDRANT_ENDPOINTS`
и `RAGGLET_REDIS_URL` перед стартом. Клиент выбирает другой сервер через
`--api URL` или `RAGGLET_API_URL`.

Дальше: [свои данные](datasets.md), [настройка сценария](configuration.md),
[разбор результатов](results.md).
