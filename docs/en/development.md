# Development

[Documentation](README.md) · [Русский](../ru/development.md)

## Environment

You need Python 3.12+, uv, and Node.js 22+. The standalone `ragglet` client supports Python 3.9+.

```sh
uv sync --frozen --extra dev
npm --prefix web ci
```

To work with a real index, start the stand:

```sh
./ragglet start
npm --prefix web run dev
```

Vite serves the UI on port 5173 and proxies `/v1` to the API.
Set `RAGGLET_API_URL` to change Vite's API target (default: `http://127.0.0.1:8000`).
Use `./ragglet start --foreground` to run the server in the current terminal.

## Checks

```sh
uv run pytest -m "not integration"
uv run ruff check src tests ragglet
npm --prefix web test
npm --prefix web run check
```

`web check` regenerates API types, checks for differences from the Git index,
then runs TypeScript and ESLint. After changing the API, first run
`npm --prefix web run gen:api` and include the updated `web/src/api/schema.d.ts`
in the change. While the type file differs from the Git index, run
`npm --prefix web run typecheck` and `npm --prefix web run lint` separately.

End-to-end tests need Qdrant on port 6333, Redis on port 6379, and the embedding model:

```sh
docker compose -f docker/docker-compose.yaml --profile qdrant up -d qdrant redis
uv run pytest -m integration
```

Tests requiring unavailable services are skipped; a skip does not verify integration.
The first model download needs internet access.
API end-to-end tests use temporary collections and result directories.

## Build the UI

```sh
npm --prefix web run build
```

Output goes to `web/dist`. The launcher builds it automatically when needed.
When starting the server directly, set `RAGGLET_UI_DIR` to an existing build directory.
Client types are generated from the Python application's OpenAPI without a running HTTP server.

## Documentation

When user-facing behavior changes, update the Russian and English pages together.
Check links, commands, and examples against current schemas. These checks are sufficient
for editorial changes; heavy experiments are unnecessary.
See [AGENTS.md](../../AGENTS.md) for documentation structure and writing rules.
