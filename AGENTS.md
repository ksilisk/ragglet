# Working on Ragglet

## Documentation

- Russian is the primary language: `README.md`, `docs/ru/`. English: `README.en.md`, `docs/en/`.
  Corresponding pages use the same filenames and link to each other for switching languages.
- When user-facing behavior changes, update the relevant RU/EN pages in the same change:
  commands, settings, API, metrics, artifacts, setup requirements, and UI.
  Internal refactoring without behavior changes does not require documentation updates.
- Keep writing concise: purpose, prerequisites, action, and expected result.
  Use short paragraphs, concrete examples, and tables for comparisons.
  Avoid repetition, promotional claims, and implementation details in user instructions.
- Keep the README focused on the overview and first experiment. Put details in topic guides.
  Do not create `docs/archive`, agent work logs, or historical plans organized by issue number.
- Verify claims against the current code. Configuration schemas and the meta API define types,
  defaults, and supported capabilities; do not maintain a separate manual YAML reference.
- Preserve important limits: metric scope, command side effects, example prerequisites,
  and comparison conditions. Do not present plans or test mocks as implemented features.
- Run example commands from the repository root unless stated otherwise.
  Label incomplete snippets and placeholders; explain commands that delete data.
- When moving pages, update links, anchors, and documentation references in code comments.
  Check that RU/EN page sets match and examples conform to the schemas and CLI.
- Keep Docker setup in the root `Dockerfile` and `compose.yaml`; document usage in the quickstart.
  Research results do not replace instructions for the current version.

## Validation

- Python: `uv run pytest -m "not integration"`; lint: `uv run ruff check src tests ragglet`.
- UI: `npm --prefix web test`, `npm --prefix web run typecheck`, `npm --prefix web run lint`.
- After API changes, regenerate types: `npm --prefix web run gen:api`.
- Integration checks require running Qdrant/Redis services and the model; a skip is not a pass.
- For documentation-only changes, checking links, examples, and consistency with the code is enough.
  Do not run heavy experiments for editorial changes.
