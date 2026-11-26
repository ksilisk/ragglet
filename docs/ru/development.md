# Разработка

[Документация](README.md) · [English](../en/development.md)

## Окружение

Нужны Python 3.12+, uv и Node.js 22+. Клиент `ragglet` отдельно поддерживает Python 3.9+.

```sh
uv sync --frozen --extra dev
npm --prefix web ci
```

Для работы с реальным индексом запустите стенд:

```sh
./ragglet start
npm --prefix web run dev
```

Vite отдаёт UI на порту 5173 и проксирует `/v1` на API.
Адрес API для Vite задаётся через `RAGGLET_API_URL` (по умолчанию `http://127.0.0.1:8000`).
Для сервера в текущем терминале используйте `./ragglet start --foreground`.

## Проверки

```sh
uv run pytest -m "not integration"
uv run ruff check src tests ragglet
npm --prefix web test
npm --prefix web run check
```

`web check` перегенерирует API-типы, проверяет отсутствие отличий от индекса Git,
затем выполняет TypeScript и ESLint. После изменения API сначала выполните
`npm --prefix web run gen:api` и включите обновлённый `web/src/api/schema.d.ts`
в изменение. Пока файл типов отличается от индекса Git, отдельно запускайте
`npm --prefix web run typecheck` и `npm --prefix web run lint`.

Сквозные тесты требуют Qdrant на 6333, Redis на 6379 и модель эмбеддингов:

```sh
docker compose -f docker/docker-compose.yaml --profile qdrant up -d qdrant redis
uv run pytest -m integration
```

При отсутствии сервисов соответствующие тесты пропускаются; пропуск не подтверждает
работоспособность интеграции. Первая загрузка модели требует интернета.
Сквозные тесты API используют временные коллекции и каталоги результатов.

## Сборка UI

```sh
npm --prefix web run build
```

Сборка попадает в `web/dist`. Лаунчер собирает её автоматически при необходимости.
При прямом запуске сервера укажите существующий каталог через `RAGGLET_UI_DIR`.
Типы клиента генерируются из OpenAPI Python-приложения, без работающего HTTP-сервера.

## Документация

При изменении пользовательского поведения обновляйте русскую и английскую страницы
вместе. Проверьте ссылки, команды и примеры по текущим схемам. Для редакторской правки
этого достаточно — тяжёлые эксперименты не нужны.
Структура документации и правила написания закреплены в [AGENTS.md](../../AGENTS.md).
