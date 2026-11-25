# Testing Strategy: Ingest/Query Split

**Current stage: unit tests only.** Unit tests are written as part of each phase. The other four test types (integration, regression, smoke and static) are designed here for review and are deferred; none of them will be built in this stage.

| Type | What it proves | Runs against | Speed |
|---|---|---|---|
| Unit | Logic: payload shape, filters, call order, role checks | Mocks | Seconds |
| Integration | Qdrant/AWS behave the way the code assumes | Real Qdrant in Docker, LocalStack | ~1 min |
| Regression | Retrieval results did not change when they shouldn't | Real Qdrant + real embeddings | ~2 min |
| Smoke | The whole system runs end to end | Everything, small fixture corpus | ~5 min |
| Static | Files, imports and config references are consistent | Source tree | Seconds |

---

## 1. Existing issues that shape these tests

These were found while designing the tests. Each one changes what a test can assume.

**`/search` always returns an empty response today.** `backend.py` checks `isinstance(qdrant_results, dict)`, but `query_qdrant` returns a list, so the branch that builds the response never runs. The regression baseline therefore cannot be captured from `/search`. It is captured from `query_qdrant` directly (section 4).

**`get_qdrant_host()` returns a filesystem path, not a URL.** It calls `get_config_path`, which resolves `http://localhost:6333` to `/Users/.../zoning/http:/localhost:6333`. Any code that relies on the default `qdrant_url` connects to the wrong address. Until task 1.8 fixes this, every test passes the URL explicitly.

**Note: neighbouring text retrieval during querying will not function after Phase 1, but is probably necessary to pull additional context per chunk.** `get_results` expands each hit to neighbouring chunk IDs (`-3..+2`) through SQLite. Nothing calls it today, but once the query side stops reading SQLite (Phase 1), this expansion has no data source on the query side. Open question: whether to restore it, and how. The likely route is to store the neighbouring text (or neighbour chunk IDs that can be fetched from Qdrant) in the payload at ingest time.

**`evals.py` has the same dict/list mismatch** (`isinstance(results, dict)` on line 278). The regression runner does not depend on `evals.py`.

---

## 2. Shared infrastructure (Phase 0)

### Test Qdrant
- `docker-compose.test.yml` runs one Qdrant container with a pinned image version. It sets `QDRANT__SERVICE__API_KEY` and `QDRANT__SERVICE__READ_ONLY_API_KEY` to fixed test values.
- It listens on a different port (`6343`) from your dev Qdrant, so tests can never touch dev data.
- Each test creates collections with a random suffix (`test_text_<uuid>`) and drops them on teardown. Tests can then run in any order and leave nothing behind.

### Vectors
Integration tests use **seeded random 1024-d vectors**, not BGE. They test Qdrant behaviour (permissions, filters, aliases), not embedding quality, and loading the model would add ~10s per run. Regression and smoke tests use the real model.

### Fixture corpus
- 3 PDFs in `test/fixtures/pdfs/`: the three smallest files in `corpus/`, or generated one-page PDFs with known text.
- Generated PDFs are better for smoke tests, because the expected chunk text is known exactly. Real corpus files are better for regression, because they reflect production content.
- Tests run against a temp-dir SQLite database, never `document_database.db`.

### Layout and commands
```
test/
  unit/          existing suite, always runs
  integration/   skipped unless QDRANT_TEST_URL is set
  regression/    skipped unless REGRESSION_BASELINE exists
  smoke/         skipped unless SMOKE=1
```
Skips use `unittest.skipUnless`, so `discover -s test` with no environment still runs only unit tests.

| Command | Runs |
|---|---|
| `make test-unit` | `python -m unittest discover -s test/unit` |
| `make test-integration` | starts the compose file, runs `test/integration`, stops the compose file |
| `make test-regression` | `test/regression` against the dev Qdrant (read-only key) |
| `make test-smoke` | starts the compose file, runs the fixture pipeline, then `test/smoke` |
| `make test-static` | ruff, import grep, config path check |

---

## 3. Integration tests

**How:** each test builds a real `QdrantWriter` or `QdrantReader` pointed at the test container with a specific key, performs one operation, and asserts on what Qdrant actually returns or stores. There are no mocks in this layer.

### Phase 1: permissions and deletion
| Case | Assertion |
|---|---|
| Writer upserts with the write key | Points exist with the full payload schema |
| Reader searches with the read key | Results come back, built from payload only |
| Upsert with the read key | `UnexpectedResponse` with status 403; point count unchanged |
| Delete with the read key | 403; points still present |
| Create collection with the read key | 403 |
| Any request with no key | 401 |
| `delete_document_points(doc)` | All points with that `document_id` are gone; other documents untouched |
| `delete_document_points(doc, keep_chunk_ids=new)` | Only the old chunks are gone; the new chunks remain |
| Replace document (upsert, then delete) | A search during the operation never returns zero results for that document |
| Delete a document with no points | No error; count unchanged |
| Payload index on `document_id` | `get_collection().payload_schema` contains it |

The "never returns zero" case uses a background thread that searches in a loop while the replace runs. It is the only concurrent test, and it can be dropped if it proves flaky.

### Phase 2: versioning
| Case | Assertion |
|---|---|
| Migrate `text` → `text_v1` + alias | Search through `text` returns the same IDs as before the migration |
| `build_version(v2)` | `text_v2` exists with the same point count as `text_v1` |
| Upsert during a build | Point lands in both `text_v1` and `text_v2` |
| Delete during a build | Point is removed from both collections |
| Delete during a build, then promote | Deleted document is absent after the alias switch |
| `promote(v2)` with a count mismatch | Raises; alias still points to `v1` |
| `promote(v2)` | Alias points to `v2`; search works through it |
| `rollback()` | Alias points back to `v1` |
| `drop_version(v1)` while the alias points to `v1` | Refused |
| Reader starts with an alias whose model does not match config | Refuses to start |

### Phase 3
This phase reruns the Phase 1 and Phase 2 suites unchanged from the new package locations. A pass proves the move changed nothing.

### Phase 4: AWS
S3 and SQS run in LocalStack, with the same compose approach.

| Case | Assertion |
|---|---|
| Presigned URL from the upload API | A PUT to it succeeds; the object exists under `uploads/` |
| Presigned URL used for a different key | Rejected by S3 |
| Upload a PDF | An SQS message appears with the object key |
| Worker consumes a message | Document ends up in SQLite and Qdrant; message deleted |
| Worker gets a corrupt PDF | Entry in the review queue; message deleted, not retried forever |
| Same file uploaded twice | Only the second version's chunks are in Qdrant |
| Uploader delete endpoint | Points gone; SQLite status marked deleted |

**IAM cannot be tested here.** LocalStack does not enforce IAM policies by default. Section 7 covers IAM.

---

## 4. Regression tests

**Purpose:** prove that Phases 1 and 3, which promise no behaviour change, really changed no search results, and that a Phase 2 rebuild with the same model reproduces the index.

### Baseline (captured once, before Phase 1)
- The queries are the 30 questions from `evals/qa_pairs_*.jsonl`.
- For each query, `query_qdrant(question, top_k=10)` runs against the current dev collection.
- The runner records `(rank, chunk_id, score)` to `test/regression/baseline.json`, along with the model name, device and Qdrant version.
- Searches use **`exact=True`** (`SearchParams(exact=True)`). HNSW is approximate, and a rebuilt graph can reorder near-ties. Exact search removes that source of noise, so any difference that remains is a real change.

### Comparison
| Phase | Pass criteria |
|---|---|
| 1 (payload backfill, reader split) | Identical chunk IDs in identical order; scores within `1e-5` |
| 2 (same-model rebuild into `v2`) | Identical chunk IDs in identical order; scores within `1e-4` |
| 3 (package move) | Identical to the Phase 1 result |
| Future model change | Not a regression test. Run evals instead; IDs are expected to differ |

Scores get a tolerance because embeddings computed on MPS and CPU can differ in the last float digits. Re-embedding in Phase 2 should run on the same device that produced the baseline.

### Report
On failure, the runner prints each query whose results differ, with the baseline and current top 10 side by side. A single mismatched query is a failure and needs explaining. There is no percentage threshold.

### Coverage limits
30 queries is a small sample. It catches systematic breakage, such as a wrong collection, a wrong model, a missing filter or a broken encoder. It will not catch a change that affects a narrow class of queries. If that matters, extend the set from the derivative questions in SQLite.

---

## 5. Smoke tests

**How:** run the real entrypoints against the fixture corpus, a temp SQLite database and the test Qdrant, then call the real API over HTTP with `TestClient` or a running uvicorn.

| Phase | Flow | Assertions |
|---|---|---|
| 1 | ingest fixtures → upsert → `POST /search` | 200; non-empty `text_response`; hits include a fixture document; query process opened no SQLite file |
| 2 | Phase 1 flow + `build_version(v2)` → `promote` → `/search` | Same hits before and after promotion |
| 3 | Same flow, using the new `ingest` and `query` entrypoints and their Docker images | Same as Phase 2; query image starts without docling installed |
| 4 | upload API → presigned PUT → worker → `/search`; delete → `/search` | Uploaded document is searchable; after delete it is not |

"Opened no SQLite file" is checked by running the query process with `DB_PATH` pointing at a path that does not exist. Any access then crashes immediately instead of passing silently.

The LLM call in `/search` uses a stub backend (`LLMBackend` that returns fixed JSON). Smoke tests should not depend on Claude availability or cost money. A separate opt-in run with the real backend can be added if wanted.

---

## 6. Static checks (Phase 3)

| Check | How |
|---|---|
| No old import paths | `grep -rE "from (pipeline\|dao\|qdrant\|content_generator)\b" ingest query core` returns nothing outside the allowed package |
| `query` never imports ingest code | `python -c "import query.app, sys; assert not {'docling','dao','ingest'} & set(sys.modules)"` |
| `core` imports nothing from `ingest`/`query` | Same check for `core` |
| Every config path resolves | Script that walks `config.yaml` `paths.*` and asserts each one exists after `resolve_path` |
| Project root is the same from every package | Script that imports `load_config` from each package and compares `PROJECT_ROOT` |
| Lint | `ruff check` |

---

## 7. IAM (Phase 4): manual

LocalStack cannot prove IAM, so this runs against the real AWS account with `aws iam simulate-principal-policy`, as a matrix of role × action × resource:

| Role | Allowed | Must be denied |
|---|---|---|
| Upload API | `s3:PutObject` on `uploads/*` | `GetObject`, `DeleteObject`, any key outside `uploads/`, SQS |
| Worker | `s3:GetObject` on `uploads/*`, `sqs:ReceiveMessage`/`DeleteMessage` | `PutObject`, other buckets |
| Query API | nothing in S3/SQS | every S3 and SQS action |

A script runs the matrix and prints pass/fail per cell. You run it, because it needs your AWS credentials.

---

## 8. Not covered

- **Load and latency.** No performance tests are planned. Add them once there is a latency target.
- **Answer quality.** This is what `evals/` is for, and the eval design is out of scope here.
- **Concurrent SQLite writes.** Deferred along with transaction thread safety.
- **Real LLM responses.** Smoke tests use a stub backend.

## 9. Decisions

Accepted:
- Smoke tests use a stub LLM backend.
- Integration and smoke tests use a separate test Qdrant on its own port, with temporary collections.

Open:
1. Does Qdrant run locally in Docker or in Qdrant Cloud? This decides whether the read-only key setup in tests matches production.
2. Fixture PDFs: generated (exact expected text) or the smallest corpus files (realistic)? The recommendation is generated for smoke and the real corpus for regression.
3. Should these run only locally, or should a CI pipeline run unit + static on every push and the rest on demand?
4. Regression search method and score tolerances (section 4).
5. Whether and how to restore neighbouring text retrieval (section 1).
