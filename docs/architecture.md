# Architecture

How the code is laid out, for contributors. What the tool does for a user is in `README.md`; the rules every change must keep are in `CLAUDE.md`. The comments and docstrings carry the measurements behind each choice.

## Pipeline: `analyzer.py`

`DocumentAnalyzer` proposes folders; it never moves anything. `analyze_directory(path, into=None, folders=None)` returns `{folder: [file names]}`, and runs these stages in order:

1. **Scan.** `_scan_directory` reads one entry per top-level file, and `_analyze_folder` turns each subfolder into a single document (its files' names and text, recursively).
   - Skipped:
     - noise (`_is_noise_entry`: dotfiles and `DEFAULT_SKIP_NAMES` unless `--include-all`; `--exclude` globs always);
     - symlinked folders (cycles);
     - folders holding `ORGANIZED_MARKER` (a previous run's output);
     - `--into`'s folders.
   - `read_content(path, db)` picks the reader by extension and returns `None` for anything else. It also returns `None` on a read failure, after one warning; such a file is clustered by name only.
   - The text of PDFs, images, audio and video is cached (`_text_key`): under a hash of the file's bytes, or for audio and video of its size, first and last MiB plus the speech settings. The cache connection (`self._text_db`) is open only during the scan and closed in a `finally`.
2. **Text.** `utils.create_weighted_text`: the name's words `path_weight` times, then the content (`None` → the name only).
3. **Embed.** `_embed`: cached in sqlite (`CACHE_PATH`, table `docs`).
   - The key includes the model revision and the prefixed text, so it survives moves and never needs invalidation.
   - Rows older than 90 days are dropped, and the file is chmod 0600.
   - Cache errors only warn; `--no-cache` bypasses both caches.
   - The model loads lazily (`model` property → `_load_model`, `local_files_only=True` first: otherwise huggingface_hub phones home on every load). `HF_HUB_DISABLE_TELEMETRY` is set at the top of `analyzer.py`, before `.embed` imports huggingface_hub, which reads it at import.
4. **Centre by language.** `_detect_languages` (stopword counts among `AUTO_LANGS` or `--lang`'s list) → `_center_by_language`. Without it, a pt+en folder clusters by language instead of by topic. A folder with fewer than two languages is centred on its own mean, which also sharpens its topics and the naming filter.
5. **Group.**
   - `--into` (`_assign_to_folders`): each document goes to the nearest archive-folder prototype within mean + `misc_threshold`·std of the archive files' distances to the mean of their folder's *other* files (leave-one-out; 1-file folders don't count). The leftovers are clustered; fewer than 3 leftovers go to Misc.
   - `folders=int` (`--folders N`): exactly N clusters, no Misc.
   - `folders=[names]`: N clusters, each named by `linear_sum_assignment` against the *uncentred* centres.
   - Otherwise `_cluster`: `_find_optimal_clusters` (silhouette picks k; elbow and Davies-Bouldin are only recorded for `--report`), then `_consensus_labels` (`CONSENSUS_RUNS` one-start KMeans runs; average linkage on how often each pair was apart, cut at k), then `_misc_labels` (far from the centroid, negative silhouette, or a cluster smaller than `min_files` → `-1` = `MISC_FOLDER`).
6. **Name.** `_organize_clusters(paths, texts, labels, embeddings, depth, parent)`:
   - `_cluster_name` drops the YAKE candidates whose embedding is less similar to the cluster's centre than the candidates' average (cached like the documents; YAKE gets `_stopwords`: its lists for the folder's languages plus `SPOKEN_STOPWORDS`, used only for names, never for language detection), then `_folder_name` takes the top 2, minus shared words and the parent's words (`Cluster_<n>` if nothing is left); or `_llm_folder_name` with `--llm-names`.
   - Two clusters with the same name merge.
   - With `depth > 1` (default 3) and a picked k, a cluster of 2·`MIN_SUBFOLDER`+ files is re-clustered (k up to one per `MIN_SUBFOLDER` files, subclusters under `MIN_SUBFOLDER` to Misc) into `Parent/Child` when its best silhouette is at least the level above's and 2+ children are left. Misfits, and a child with no words of its own (the parent was named after it), stay in `Parent`. `--folders` never gets subfolders.
   - `--spaced-names` changes `_` to spaces only in names made here, never in `--into`'s folders or the user's own.
7. **Finish.**
   - `_keep_stems_together` keeps `report.pdf` and `report.docx` together.
   - `sensitive_kinds` flags CPF and card numbers.
   - `self.last_run` stores `paths`, `texts`, `contents` (what was read, for the app's preview: nothing is read twice), `embeddings`, `k_scores`, `scores` (cosine to the folder centre) and `sensitive`; `report.py`, the plan file and the app read it.

`split_folder(name, files)` is the app's Split: it re-clusters part of `last_run` into `name/Child` folders.

Everything works on plain lists and numpy object arrays. pandas was removed because it turned a missing `Content` into a truthy `NaN`, which crashed the sensitive check.

## Modules

**`organize.py`**: the filesystem side, stdlib only.
- `organize_files(folders, source, target=None, copy=False)` creates folders level by level and drops `ORGANIZED_MARKER` only into folders it creates. With `--into`, the destinations are the user's own folders, and those must stay visible to later runs.
- It appends to a manifest (`MANIFEST_PREFIX…json`, a unique name from `mkstemp`) one flushed JSON line per move, so even a run killed midway is undoable; `read_manifest` also reads the older JSON-list form. It writes `HISTORY_PATH` (`$XDG_STATE_HOME/file-organizer/history.jsonl`) when the first file moves and again at the end (`read_history` keeps one entry per manifest), and returns the manifest path or `None`.
- `undo_organize(manifest)` deletes a copy only while its original exists and the copy is unchanged (`_unchanged`, `filecmp`), removes marker-only folders bottom-up, deletes the manifest when nothing was skipped, and returns `(entries, skipped)`.
- `read_history()` returns runs newest first.

**`utils.py`**: readers.
- `read_file(path, max_chars)` handles pypdf (`_ocr_pdf` fallback for scans, `_join_spacing_accents`), `ZIPPED_XML_FORMATS` (docx/pptx/odt/xlsx, stdlib zip+XML), `_rtf_to_text`, chardet-decoded `TEXT_FILES` (`.ics`: only its events' summary, description and location), `HTML_FILES` (`_HtmlText`, stdlib `html.parser`, scripts and styles dropped) and `ARCHIVE_FILES` (`_archive_names`: the member names as words; a zip's central directory, a tar's headers streamed up to `ARCHIVE_READ_BYTES`; nothing is extracted). It raises on bad files and leaves the logging to the caller.
- `ocr_image` runs the `tesseract` binary when present, in `tsv` mode: it keeps the words read with `OCR_MIN_CONF`+ confidence, and returns `None` when those are under half the words (a photo) or under `OCR_MIN_CHARS`. `_ocr_pdf` goes through it for each page image of a scan.
- Audio and video (`read_audio_metadata`, the `[audio]` extra): tags and the first `TRANSCRIBE_SECONDS` of the sound track, decoded by PyAV (no `ffmpeg` binary) and transcribed by faster-whisper (`WHISPER_MODEL`, pinned and loaded like the embedding model), language detected per file unless `--lang` names one. Without the extra it returns `None`, with one warning.
- `sensitive_kinds` uses CPF check digits and Luhn on 13-19 digits starting 2-6. It is a hint for a human, never an action. CNPJ is deliberately not flagged, because every letterhead has one.

**`embed.py`: `Embedder`** runs `intfloat/multilingual-e5-small` on onnxruntime (no torch): 512 tokens, mean pooling, L2-normalized, batches of 8. The int8 ONNX file was 38% faster but only 0.987 cosine to the reference, so it was rejected.

**`main.py`**: the CLI.
- `--history`, `--undo` (`last` = the newest run not yet undone) and `--apply` short-circuit before any analyzer is built.
- Otherwise it builds `DocumentAnalyzer` from the flags, prints the structure, and stops at `--dry-run`/`--plan`. If not stopped, it confirms (or takes `-y`) and calls `_organize`, which runs `organize_files` and prints the undo command.
- `--into` becomes the target (over `--target-dir`).
- Config: `_load_config()` reads `CONFIG_PATH` before the parser is built, and every flag's `default=` comes from it, so an explicit flag always wins.
- `gui()` is `main()` with `--ui`; it backs the `file-organizer` gui-script, which shows no console on Windows.

**`plan.py`**: the `--plan` text format (header with source/target, `[Folder]` sections, `score<TAB>file` lines, `# sensitive:` comments).
- `validate_folders` rejects `\`, `:`, empty/`.`/`..` path parts, separators in file names, duplicates, and files that aren't in the source.
- `parse_folders` reads `--folders`: `""` → `None`, digits → int, otherwise validated names.

**`app.py`**: `App(tk.Tk)`, a native window calling the analyzer directly (no server).
- Analysis and Split run in `_background` threads; results come back through a `queue.Queue` that `_poll` drains with `after`, because Tk isn't thread-safe.
- `_Progress` turns the package's INFO logs into the status line.
- It uses its own light/dark theme on ttk `clam` (`PALETTES`, `_apply_theme`), on all OSes. Without `--theme`, it opens with the one last picked with the button (`THEME_PATH`, next to the history), else the system's (`_system_dark`).
- It speaks Portuguese when the locale starts with `pt` (the `PT` dict + `t()`); pipeline messages stay English.
- The map is a squarified treemap (`_squarify`) or t-SNE dots (`report.tsne_xy`).

**`report.py`**: `--report DIR` writes `map.png`, `k_selection.png` and `similarity.png`. matplotlib is optional (the `[viz]` extra) and imported lazily. The map uses one highlight hue plus outlines and labels, because more than 3 categorical colours on one scatter fails colour-blind checks.

## Tests and CI

- `test_analyzer.py`: `TestDocumentAnalyzer.setUp` patches `Embedder`, `yake.KeywordExtractor`, `HISTORY_PATH` and `CACHE_PATH`. `self.mock_model`/`self.mock_kw_extractor` are configured per test. `TestRoadmapFeatures` calls `TestDocumentAnalyzer.setUp(self)` instead of subclassing, which would rerun every inherited test.
- `test_quality.py` (`RUN_QUALITY=1`) checks the demo against `examples/demo_topics.tsv` (adjusted Rand ≥ 0.8, no monolingual folders) and proves the offline claim. After `_load_model()` warms the cache, `offline_guard` refuses *and records* any non-loopback socket use. Recording matters because huggingface_hub silently falls back to its cache when a request fails.
- CI: unit tests run on ubuntu/windows/macos × 3.12 plus ubuntu × 3.14, Linux under `xvfb-run`, so the app tests run on every OS; then `pip install .` and `organize-files --version` check the installed package. The quality job caches the HF model under the key `hf-e5-small-onnx-<revision>`.
- `release.yml` (each published release, or by hand on any branch) builds the app with PyInstaller on the three systems, then opens it on the demo as a new user would, with no model cached and, on Windows, no console, and waits for the demo's vectors to reach the cache. Run it before merging an update of huggingface_hub, onnxruntime or PyInstaller: the unit tests don't cover a first run.
- `examples/benchmark_llm.py` compares the folders with those of a local LLM asked about each file. By hand only: it needs a loopback LLM server.
- `docs/index.html` is the website (GitHub Pages, `main` → `/docs`): one static file, no build, and nothing loaded from other sites. Its folders and amber marks, and `docs/img/app.png` and `app-dark.png`, are the app on `examples/demo`: update them when the demo's result or the window changes. The logo is `docs/logo.svg`, drawn again by `app.py`'s `_folder_icon`; `docs/icon.png` is exported from that function.
- README charts: `organize-files examples/demo --dry-run --report docs/img`. The demo texts are Wikipedia excerpts (CC BY-SA); their credits live in `examples/ATTRIBUTION.md`, outside `demo/`, so the credits file isn't clustered too.
