# Ragglet

**Воспроизводимые эксперименты с поиском в RAG.**

[English](README.en.md) · [Документация](docs/ru/README.md) · [Быстрый старт](docs/ru/quickstart.md)

Ragglet помогает сравнивать качество и скорость поиска: собрать индекс, изменить
сценарий, запустить эксперимент и разобрать результаты в веб-интерфейсе.
Конфигурации, метрики и окружение сохраняются вместе с каждым прогоном.

## Возможности

- Датасеты BEIR: локальные файлы и Hugging Face.
- Поиск в Qdrant, гибридный поиск с BM25 и объединение нескольких источников.
- Реранкинг, сборка контекста и опциональная генерация ответа.
- nDCG, Recall, MRR, задержки, пропускная способность и аналитика кэша.
- Сравнение прогонов в UI, экспорт графиков, таблиц и исходных результатов.
- Один REST API для веб-интерфейса, CLI и скриптов.

## Первый эксперимент

Нужны Git, Python 3.9+ для лаунчера и Docker с Compose.
На Linux — Docker Engine 25+ и Compose 2.20.2+; на macOS — Docker Desktop 4.34+
с включённым **Settings → Resources → Network → Enable host networking**.
Первая сборка и загрузка модели требуют интернета.

```sh
git clone https://github.com/ksilisk/ragglet.git
cd ragglet
./ragglet start --docker --open
```

В интерфейсе: **Собрать NFCorpus → Открыть nfcorpus_vector → Запустить**.
Подтвердите пересоздание коллекции и дождитесь сборки перед запуском сценария. Датасет NFCorpus скачивается с Hugging Face;
ключи провайдеров не нужны. UI доступен по адресу [localhost:8000](http://127.0.0.1:8000).

Тот же эксперимент из терминала:

```sh
./ragglet build nfcorpus
./ragglet run nfcorpus_vector
./ragglet stop --services
```

Результаты этого сценария сохраняются в `results/nfcorpus_vector/`; остановка сохраняет индексы и данные.
Для запуска на ускорителе хоста см. [нативный режим](docs/ru/quickstart.md#нативный-запуск).

В базовой поставке — два HF-индекса: **NFCorpus** (vector/hybrid) и **SciFact**
(vector/rerank). [Запуск и сравнение четырёх сценариев](docs/ru/quickstart.md#два-индекса-четыре-сценария).

## Как это устроено

```mermaid
flowchart LR
    UI[Веб-интерфейс] --> API[REST API]
    CLI[CLI и скрипты] --> API
    API --> Worker[Очередь и воркер]
    Worker --> Index[Сборка индекса]
    Worker --> Run[Эксперимент]
    Index --> Qdrant[(Qdrant)]
    Run --> Qdrant
    Run --> Results[Метрики и артефакты]
```

## Документация и примеры

| Задача | Материал |
|---|---|
| Подготовить свои данные и сценарий | [Датасеты](docs/ru/datasets.md), [конфигурация](docs/ru/configuration.md) |
| Понять и сравнить результаты | [Метрики](docs/ru/metrics.md), [результаты](docs/ru/results.md) |
| Автоматизировать эксперименты | [REST API](docs/ru/api.md) |
| Изменить код | [Архитектура](docs/ru/architecture.md), [разработка](docs/ru/development.md) |
| Проверить несколько узлов | [Кластер Qdrant](docker/cluster/README.md), [независимые источники](docker/fanout/README.md) |
| Разобраться с ошибкой | [Частые проблемы](docs/ru/troubleshooting.md) |

Ragglet — исследовательский стенд для retrieval-бенчмарков. Поддерживаемое хранилище —
Qdrant; оценки качества сгенерированных ответов нет. API не имеет авторизации
и по умолчанию слушает только локальный адрес.

Лицензия: [MIT](LICENSE).
