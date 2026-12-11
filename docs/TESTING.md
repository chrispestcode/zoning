# Testing Strategy

**Current stage: unit tests only.** Unit tests are written as part of each phase. Every other layer below is designed here for review and deferred until its phase.

- [Running the unit tests](#running-the-unit-tests)
- [Test layers](#test-layers)
  - [Database rule](#database-rule)
- [1. Known issues that shape these tests](#1-known-issues-that-shape-these-tests)
- [2. Shared infrastructure](#2-shared-infrastructure)
  - [Local services](#local-services)
  - [Isolation](#isolation)
  - [Vectors and fixtures](#vectors-and-fixtures)
  - [Layout and commands](#layout-and-commands)
- [3. DAO contract tests](#3-dao-contract-tests)
  - [Coverage](#coverage)
- [4. Integration tests](#4-integration-tests)
  - [Qdrant (Phases 1–2)](#qdrant-phases-12)
  - [Postgres (Phase 4)](#postgres-phase-4)
  - [AWS (Phase 6)](#aws-phase-6)
  - [Phase 3](#phase-3)
- [5. Regression tests](#5-regression-tests)
  - [Baseline](#baseline)
  - [Pass criteria](#pass-criteria)
  - [Limits](#limits)
- [6. End-to-end tests](#6-end-to-end-tests)
- [7. Static checks](#7-static-checks)
- [8. IAM (Phase 6): manual](#8-iam-phase-6-manual)
- [9. Not covered](#9-not-covered)
- [10. Decisions](#10-decisions)
- [11. Notes](#11-notes)

## Running the unit tests

This section gives the command that runs today's unit tests, which needs no services and no `make`.

From the project root:

```bash
cd src
uv run --with pytest python -m pytest test -q
```

- **Run from `src/`.** Modules import each other from the top level (`from dao.document_database import ...`), so `src/` must be on the import path.
- **Use `python -m pytest`, not bare `pytest`.** `python -m` puts the current directory on the import path; bare `pytest` does not, and collection fails.
- **`--with pytest`** supplies pytest for the run, because it is not a project dependency.

Narrower runs, from `src/`:

| Scope | Command |
|---|---|
| One file | `uv run --with pytest python -m pytest test/test_qdrant.py -q` |
| One test class | `uv run --with pytest python -m pytest "test/test_backend.py::SearchEndpointTest" -q` |
| Name match | `uv run --with pytest python -m pytest test -q -k upsert` |
| Stop at first failure, show failures | `uv run --with pytest python -m pytest test -q -x -rf` |

## Test layers

| Layer | What it proves | Runs against | When it runs | Speed |
|---|---|---|---|---|
| Unit | Logic: payloads, filters, call order, roles, SQL behaviour | Mocks; SQLite in a temp file for DAO code | Every change | Seconds |
| DAO contract | Both database classes behave identically | SQLite always; Postgres service when available | Every change (SQLite), before merge (Postgres) | Seconds / ~30s |
| Integration | External services behave the way the code assumes | Postgres + Qdrant containers, LocalStack | Before merge | ~1–2 min |
| Regression | Retrieval results did not change when they shouldn't | Qdrant with real embeddings, exact search | Phases that promise no behaviour change | ~2 min |
| End-to-end | The deployed system works from upload to answer | Local compose stack, then staging on Porter | Before merge (local), after each staging deploy | ~5–10 min |
| Static | Files, imports and config references are consistent | Source tree | Every change | Seconds |

### Database rule
- **Quick tests use SQLite.** Unit tests and the SQLite half of the contract suite use a fresh temp-file database per test, so they need no services.
- **Postgres is the production database.** Every DAO behaviour is also proven against a real Postgres service (the contract suite), and the end-to-end suite runs only on Postgres.
- **No test ever opens the real `document_database.db`.**

---

## 1. Known issues that shape these tests

**Resolved in Phase 1:**
- `/search` always returned an empty response.
- `get_qdrant_host()` returned a file path.
- `evals.py` had the same dict/list mismatch as `/search`.

**Open: neighbouring text retrieval.** Neighbouring text retrieval during querying will not function after Phase 1, but is probably necessary to pull additional context per chunk. `get_results` expanded each hit to neighbouring chunk IDs (`-3..+2`) through SQLite, and the query side no longer reads the database. If this is restored, neighbour text (or neighbour chunk IDs that can be fetched from Qdrant) has to be stored in the payload at ingest time.

**Open: SQLite and Postgres differ in ways the code may silently rely on.** The contract suite exists to catch these:

| Difference | Risk |
|---|---|
| Row order without `ORDER BY` | SQLite usually returns insertion order; Postgres guarantees nothing. Any method whose callers depend on order breaks. |
| Timestamps | SQLite stores `STRFTIME` strings; Postgres `TIMESTAMPTZ` comes back as `datetime`, but the models declare `CreatedAt: str`. |
| Binary columns | `BLOB` vs `BYTEA`. Embeddings and compressed derivatives must round-trip byte for byte. |
| New row IDs | `cursor.lastrowid` vs `RETURNING id`. |
| Parameter placeholders | `?` vs `%s`. |
| Error types | `sqlite3.Error` vs `psycopg.Error`. The chunker and embedder currently catch `sqlite3.Error` directly. |
| Transactions | Postgres aborts the whole transaction after any error; SQLite does not. |
| Bound-parameter limits | They differ, which affects `get_chunks_by_ids` batching. |

---

## 2. Shared infrastructure

### Local services
`docker-compose.test.yml` runs pinned versions of:
- **Postgres**, on a port separate from any dev database.
- **Qdrant**, with test values for `QDRANT__SERVICE__API_KEY` and `QDRANT__SERVICE__READ_ONLY_API_KEY`. Production uses Qdrant Cloud with database API keys (one read-write, one read-only). The local container reproduces the same read/write split.
- **LocalStack**, for S3 and SQS. Added in Phase 6.

### Isolation
- **SQLite tests:** a new temp-file database per test.
- **Postgres tests:** a new schema per test class (`test_<uuid>`), created from the migration files and dropped on teardown. Tests run in any order and leave nothing behind.
- **Qdrant tests:** collections named `test_<collection>_<uuid>`, dropped on teardown.

### Vectors and fixtures
- **Integration tests** use seeded random 1024-d vectors, not BGE.
- **Regression and end-to-end tests** use the real model.
- **Fixture corpus:** 3 PDFs in `test/fixtures/pdfs/`. Generated one-page PDFs with known text for end-to-end, real corpus files for regression.
- **LLM:** a stub `LLMBackend` that returns fixed JSON in every automated layer. A separate opt-in run can use the real backend.

### Layout and commands
```
test/
  unit/          always runs; SQLite and mocks only
  contract/      SQLite always; Postgres skipped unless POSTGRES_TEST_URL is set
  integration/   skipped unless the compose services are up
  regression/    skipped unless REGRESSION_BASELINE exists
  e2e/           skipped unless E2E_TARGET is set (local | staging)
```

| Command | Runs |
|---|---|
| `make test-unit` | `test/unit` and `test/contract`, SQLite only |
| `make test-contract` | `test/contract` on SQLite and on Postgres (starts Postgres) |
| `make test-integration` | starts compose, runs `test/integration`, stops compose |
| `make test-regression` | `test/regression` with the read-only key |
| `make test-e2e-local` | starts compose, runs the fixture pipeline, then `test/e2e` |
| `make test-e2e-staging` | `test/e2e` against the staging URLs, using staging secrets |
| `make test-static` | ruff, import checks, config path check |

These `make` targets are planned and do not exist yet. Until they do, use the command in [Running the unit tests](#running-the-unit-tests).

---

## 3. DAO contract tests

**How:** one test mixin, `DocumentDatabaseContract`, holds every test and talks only to `self.db`. Two subclasses provide the database:
- `SqliteContractTest` builds `SqliteDocumentDatabase` on a temp file. Always runs.
- `PostgresContractTest` builds `PostgresDocumentDatabase` on a fresh schema. Skipped unless `POSTGRES_TEST_URL` is set.

The same test code proves both classes behave identically. A test written once can't drift between the two.

### Coverage
| Area | Cases |
|---|---|
| Schema | Tables, constraints and indexes exist after migration; migrating twice is a no-op |
| Inserts | Each `insert_*` returns the new IDs in input order; a failed row is reported and the others still insert |
| Reads | Each `get_*` returns the models that were inserted; empty tables return `[]`; missing IDs map to `None` where documented |
| Ordering | Every method callers depend on returns a stable, explicit order |
| Types | Embedding bytes and compressed derivative text round-trip exactly; timestamps come back as strings in one format; unicode text is preserved |
| Status | `update_*_status` and `complete_documents` move only the intended rows; `complete_documents` waits until all of a document's chunks are done |
| Transactions | `transaction()` commits both writes or neither; an error rolls back; nested calls join the outer one; the connection is usable after a rollback (the Postgres aborted-transaction case) |
| Errors | Both classes raise the same database-agnostic error type |
| Batching | `get_chunks_by_ids` with more IDs than either database's parameter limit |
| Injection | Values containing quotes, `;` and SQL keywords are stored literally and drop nothing |
| Review queue | Failed IDs are recorded in the same format by both classes |

---

## 4. Integration tests

**How:** real clients against the compose services. No mocks.

### Qdrant (Phases 1–2)
| Case | Assertion |
|---|---|
| Writer upserts with the write key | Points exist with the full payload schema |
| Reader searches with the read key | Results come back, built from payload only |
| Upsert, delete or create collection with the read key | 403; nothing changed |
| Any request with no key | 401 |
| `delete_document_points(doc)` | All of that document's points are gone; other documents untouched |
| `delete_document_points(doc, keep_chunk_ids=new)` | Only the old chunks are gone |
| Replace a document | Searches during the replacement never return zero results for it |
| Payload index | `document_id` appears in the collection's payload schema |
| Documents collection | Vectorless collection accepts points and returns them by ID |
| Versioning (Phase 2) | Alias switch, dual writes during a build, deletes during a build stay deleted after promotion, a count mismatch blocks promotion, rollback, dropping the live version is refused |

### Postgres (Phase 4)
| Case | Assertion |
|---|---|
| Migrations from empty | Schema matches the migration files |
| Data migration from SQLite | Row counts, IDs and checksums of binary columns match the source |
| Connection pool | Concurrent reads succeed; the pool recovers after the server restarts |
| Two writers | Two ingest processes writing at once leave no partial documents |

### AWS (Phase 6)
S3 and SQS run in LocalStack:
- A presigned upload lands under `uploads/`.
- A presigned URL used for a different key is rejected.
- An upload produces a queue message.
- The worker processes a message.
- A corrupt PDF goes to the review queue, not an endless retry.
- A re-upload leaves only the new chunks.
- Delete removes the document.

LocalStack does not enforce IAM; see section 8.

### Phase 3
Reruns every integration suite unchanged from the new package locations.

---

## 5. Regression tests

**Purpose:** prove that the phases promising no behaviour change didn't change search results:
- Phase 1 (payloads and the reader/writer split).
- Phase 2 (a same-model rebuild).
- Phase 3 (moving packages).
- Phase 4 (switching the ingest database).

### Baseline
- The 30 questions from `evals/qa_pairs_*.jsonl`.
- `top_k=10`, recorded as `(rank, chunk_id, score)` along with the model, device and Qdrant version.
- Searches use exact mode (`SearchParams(exact=True)`). HNSW is approximate, and a rebuilt graph can reorder near-ties. Exact search removes that noise, so any remaining difference is real.

### Pass criteria
| Phase | Criteria |
|---|---|
| 1, 3 | Identical chunk IDs in identical order; scores within `1e-5` |
| 2 | Identical IDs and order after a same-model rebuild; scores within `1e-4` (re-embedded on the baseline device) |
| 4 | Re-ingesting the fixture corpus through Postgres gives the same chunk texts, and therefore the same IDs and order |
| Model change | Not a regression test. Run evals instead |

### Limits
30 queries catch systematic breakage, not narrow regressions. The set can be extended from derivative questions.

---

## 6. End-to-end tests

**How:** the real system with the stub LLM, driven over HTTP. There are two targets:
- **Local:** the compose stack (Postgres, Qdrant, LocalStack) with services started from their Docker images.
- **Staging:** the Porter staging environment, with Postgres, a staging Qdrant Cloud cluster and the deployed services. It runs after every staging deploy, and its failure blocks promotion to production.

| Phase | Flow | Assertions |
|---|---|---|
| 1–2 | ingest fixtures → upsert → `POST /search` | 200; non-empty answer; hits include a fixture document; the query service has no database credentials |
| 3 | Same flow using the `ingest` and `query` images | Same results; the query image has no docling |
| 4 | Same flow with ingest on Postgres | Same results as on SQLite |
| 5 | Same flow on staging | Same results; TLS everywhere; the database and Qdrant are unreachable from outside |
| 6 | upload → presigned PUT → worker → `/search`; re-upload; delete | Uploaded document searchable; re-upload leaves no old chunks; deleted document gone |

---

## 7. Static checks

| Check | How |
|---|---|
| No old import paths | grep for pre-refactor module paths returns nothing |
| `query` never imports ingest code | importing the query app loads no `docling`, `dao` or `ingest` modules |
| `core` imports nothing from `ingest` or `query` | same check for `core` |
| Every config path resolves | walk `paths.*` in `config.yaml` and assert each exists |
| One project root | every package resolves the same root |
| No SQLite-only SQL outside the SQLite class | grep for `STRFTIME`, `lastrowid`, `INSERT OR` and `?` placeholders outside `SqliteDocumentDatabase` |
| Lint | `ruff check` |

---

## 8. IAM (Phase 6): manual

LocalStack can't prove IAM, so this runs against the real cloud account with a policy simulator. The matrix is role × action × resource:

| Role | Allowed | Must be denied |
|---|---|---|
| Upload API | write objects under `uploads/` | read, delete, other prefixes, queue access |
| Worker | read `uploads/`, receive and delete queue messages | writing objects, other buckets |
| Query API | nothing in storage or queues | every storage and queue action |

A script prints pass or fail per cell. You run it, because it needs your cloud credentials.

---

## 9. Not covered

- **Load and latency:** add once there are targets.
- **Answer quality:** covered by `evals/`.
- **Real LLM responses:** opt-in run only.

## 10. Decisions

Accepted:
- **Qdrant:** Qdrant Cloud, with separate read-write and read-only database API keys.
- **Hosting:** self-hosted through Porter.
- **Ingest database:** Postgres in deployed environments; SQLite for quick tests.
- **LLM in automated tests:** stub backend.
- **Test Qdrant:** a local container on its own port, with temporary collections.

Open:
1. Which cloud account Porter deploys into (AWS is assumed by the existing S3 code).
2. What issues uploader and querier identities.
3. Fixture PDFs: generated, or the smallest corpus files.
4. CI scope: which layers run on every push and which on demand.
5. Regression tolerances.
6. Whether and how to restore neighbouring text retrieval.


## 11. Notes
* 
* TODO: test plan
* get_connection
* transaction
* _in_transaction
* create_tables
* is_file_processed
* insert_document
* insert_chunks
* insert_images
* insert_table_data
* insert_form_data
* insert_metadata
* insert_derivatives
* insert_qa_pairs
* get_derivatives_by_document_id
* get_derivatives
* get_random_derivatives
* get_qa_pairs
* get_documents
* get_images_not_completed
* get_tables_not_completed
* get_forms_not_completed
* get_document_by_id
* get_chunks
* get_chunks_by_document_id
* get_unique_chunk_ids_from_derivatives
* is_document_generated
* get_images
* get_forms
* get_forms_by_document_id
* get_tables
* get_chunks_by_ids
* _record_failed_ids
* get_image_by_id
* get_table_by_id
* get_form_by_id
* get_metadata
* get_metadata_by_document_id
* insert_embedding_by_chunk_id
* update_document_status
* complete_documents
* update_chunk_status
* update_form_status
* update_image_status
* update_table_status


per table:
* validate input shape
* validate failures
* validate process -> existence of table, inserting, getting, inserting (idempotency), updates, delete
* validate drop-proof
* validate sql injection proof
* validate db connection integrity
* validate output shape

per db:
* validate cascading deletes
* validate joins
