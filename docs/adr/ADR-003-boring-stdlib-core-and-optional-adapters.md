# ADR-003: Boring Standard-Library Core with Validation-Before-Import Adapters

## Status
Accepted

## Context
Portfolio and production diagnostic tools often pull in heavy stacks (FAISS, PyTorch, LangChain, Streamlit, cloud SDKs) as mandatory runtime dependencies. That creates brittle installs, slow CI matrices, and masked bugs where input validation breaks in minimal containers without optional extras.

## Decision
Keep the core `rag_chunk_attr` package strictly zero-dependency Python 3.11+ standard library (plus SQLite via `sqlite3` for relational views). Place optional integrations (`faiss`, `sentence_transformers`, Vertex AI Search JSON wire payloads, OpenAI GPT-4 JSON wire payloads, and the `streamlit` dashboard) behind explicit adapter boundaries where every input contract is validated BEFORE importing any optional package.

## Consequences
- `make verify` runs cleanly in a bare Python virtualenv with no network and zero native wheel compilation.
- Unit tests monkeypatch `builtins.__import__` to refuse `faiss` and `sentence_transformers`, pinning the invariant that invalid arguments raise `AdapterValidationError` before any optional import runs.
- Teams deploying on GCP or AWS can swap in the wire adapters without rewriting attribution logic or SQL schemas.
