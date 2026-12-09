# Project Conventions

## Comments and docstrings

- **No inline comments.** Code changes are explained in review, not in the code.
- **Every function and method gets a Google-style docstring:** a one-line summary, then `Args`, `Returns`, `Raises` or `Yields` where they apply. Test methods are exempt; test helper functions are not.
- **Examples go only on pure functions.** A pure function's output depends only on its arguments, and it has no side effects: no I/O, no environment or config reads, no network, no cached or shared state, no mutation. Its `Example:` section shows a realistic call and where it is used.
- **No examples on impure functions**, including:
  - getters, setters and factories, especially cached ones such as `get_content_generator`;
  - functions that read the environment, config, `sys.argv` or the filesystem;
  - functions that call the database, Qdrant, S3 or an LLM;
  - test helpers that patch, read mock state or touch the filesystem.
- **Keep docstrings abstract.** Describe what a function does and what it guarantees, not how the system is deployed or secured. Leave out which service holds which key, environment variable names in prose, hosts, ports, account IDs and storage internals.

| Pure (example allowed) | Impure (no example) |
|---|---|
| `build_chunk_payload`, `build_supplemental_payload`, `_as_text`, `_to_response_fields` | `_api_key` (reads env), `_connect` (opens client), `get_qdrant_reader` / `get_content_generator` (cached factories) |
| Test builders: `make_chunk`, `make_document`, `make_form`, `chunk_point`, `hit` | `collect_pdf_files` (filesystem), `parse_args` (may read `sys.argv`), `_start_patch`, `make_corpus` |

## .MD Structure
- **Table of Contents** .md documents should contain a bulleted table of contents at the start of the text for each heading.
- Provide at least one descriptive sentence for subsection about the purpose and scope of its content.