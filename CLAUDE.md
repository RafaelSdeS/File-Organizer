# CLAUDE.md

Guidance for Claude Code in this repository. Read `docs/architecture.md` (pipeline stages, module map, test layout) before changing the pipeline; user-facing behaviour is in `README.md`.

## What this is

A CLI (`organize-files`) and a tkinter app (`file-organizer`, or `--ui`) that cluster a folder's documents by content (multilingual e5 embeddings + KMeans), name the folders with YAKE keywords, and move the files, or file them into existing folders (`--into`).

**100% local.** The only network access is the one-time model download; `tests/test_quality.py`'s offline guard enforces it. Anything that talks to a server is loopback-only: `--llm-names` posts to 127.0.0.1:11434 with proxies disabled, and the app opens no port. There is deliberately no host option.

Python 3.12+ (numpy 2.5 has no 3.11 wheels).

## Commands

```bash
pip install -e .                                   # or: pip install -r requirements.txt
python -m src.document_analyzer.main PATH          # CLI; flags in main.py::parse_args
python -m unittest discover tests                  # OMP_NUM_THREADS=1 on a busy machine
python -m unittest tests.test_analyzer.TestDocumentAnalyzer.test_extract_keywords
RUN_QUALITY=1 python -m unittest tests.test_quality   # real model (~470 MB download once)
```

## Rules

- Nothing moves without an explicit opt-in (the confirm prompt, `-y`, or the app's Apply).
- `organize.py` never overwrites: it checks before `shutil.move`, because a POSIX rename clobbers silently. Undo follows the same rule in reverse.
- `organize.py` stays stdlib-only and never prints, so `--apply`, `--undo` and Apply never load the model; `main.py` does the printing.
- `plan.validate_folders` is the trust boundary for user-edited names (plan files, renames in the app). Route new inputs through it.
- Which extensions get read is decided only by `READABLE_FILES`, `AUDIO_FILES` and `IMAGE_FILES` in `utils.py`.
- If the PDF/OCR readers return different text, bump the version at the end of `analyzer._text_key`; for the audio/video reader, the version at the end of its media key. CI can't see this: before merging a pypdf update, compare `utils.read_file` on real PDFs with both versions (7.2.0 changed 56 of 381, 7.4.2 41).
- If you change the model: set a new `EMBEDDING_REVISION`, re-check the token limit and the `"query: "` prefix, and change the CI cache key `hf-e5-small-onnx-<revision>` (cache keys are immutable).
- Comments hold the measurements behind each choice; keep them when you change the code they justify.

## Tests

- Patch names where they're looked up, with the `src.` prefix (`src/` is a package in a checkout). Example: `src.document_analyzer.analyzer.Embedder`.
- Never touch real state: any test that analyzes or organizes patches `src.document_analyzer.organize.HISTORY_PATH` and `src.document_analyzer.analyzer.CACHE_PATH`. `TestDocumentAnalyzer.setUp` does both; `TestApp.setUp` also patches `app.THEME_PATH`, which `toggle_theme` writes.
- `test_main.py` mocks `main.DocumentAnalyzer` and `main.organize_files` in `setUp`. New analyzer knobs go in `NEW_KNOB_DEFAULTS`.
- `test_app.py` needs Tk and a display; it skips without one (CI's Linux job runs it under `xvfb-run`). `test_quality.py` runs only with `RUN_QUALITY=1`.
