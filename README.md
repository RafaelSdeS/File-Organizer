<img src="docs/logo.svg" width="96" alt="">

# File Organizer

**[Website and downloads](https://rafaelsdes.github.io/File-Organizer/)**

[![Tests](https://github.com/RafaelSdeS/File-Organizer/actions/workflows/tests.yml/badge.svg)](https://github.com/RafaelSdeS/File-Organizer/actions/workflows/tests.yml)

A local CLI (and a desktop app, `file-organizer`) that reads the documents in a folder, groups them by what they are *about*, and moves them into folders named after each group's keywords. Everything runs on your machine; the only network access is a one-time download of the models, and a test proves it.

Why this and not an LLM that sorts file by file? It looks at the whole folder at once, so the folders come from your documents, not from a generic list of categories. It runs on a CPU in minutes with a 470 MB model, gives the same answer every time, and can file new documents into the folders you already have (`--into`), so moving a file by hand is all it takes to teach it.

Compared with Qwen3.5-9B asked about each file and shown the folders made so far, it ties on the demo (agreement 0.90 vs 0.88; the demo was used to tune this tool) and is ahead on 162 real documents from 11 projects (0.44 vs 0.14 to 0.26, depending on file order). Those took 27 s on a laptop CPU, against 146 s for the LLM on an RTX 4060. One model and one prompt; `examples/benchmark_llm.py` repeats the test.

`examples/demo/` is a flat folder of 68 Wikipedia excerpts: 8 topics with 8 texts each, half Portuguese and half English, plus 4 one-offs. After `organize-files examples/demo`, with no options:

```
examples/demo/
├── Piano_orquestra/                (8)  bach_bio, mozart, orquestra, beethoven, …
├── Redes_neurais_gradient_descent/ (8)  transformers-notes, gradient_descent, svm, deep learning resumo, …
├── Buenos_aires_cidade/            (8)  rio de janeiro, buenos_aires, porto-alegre, salvador, …
├── Solar_system_jupiter/           (8)  buraco-negro, mars - overview, Via Lactea, supernova, …
├── Acarajé_feijoada/               (8)  feijoada, acaraje-recipe, tapioca (1), moqueca_capixaba, …
├── Stock_exchange_central_bank/    (7)  stock market basics, bolsa de valores, inflacao, PIB, …
├── World_cup_fifa/                 (7)  penalty_kick, flamengo, fifa, pele, copa-do-mundo, …
├── Virus_vaccination/              (7)  flu_notes, vacinas, virus, penicilina, antibiotics, …
└── Misc/                           (7)  apicultura, knitting, origami, xadrez, diabetes, juros, …
```

The languages are detected on their own, and each folder mixes both: `redes neurais` (pt) sits next to `gradient_descent` (en). Each of the eight topics gets one folder, and no folder mixes topics. Five come out complete; football, medicine and economics each lose one text to `Misc`, which also takes all four one-offs. Agreement with the true topics is 0.90 (adjusted Rand index, 1.0 = perfect). Folder names are the clusters' top keywords, so some are better than others (`Solar_system_jupiter`).

## How it works

```mermaid
flowchart LR
    A["Files<br/>pdf · docx · pptx · odt · xlsx · rtf<br/>txt · md · html · code · zip/tar names<br/>audio · video · images"] --> B["Read text<br/>+ filename words"]
    B --> C["Embed (cached)<br/>multilingual-e5-small"]
    C --> D["Detect language,<br/>center per language"]
    D --> E["Pick k<br/>silhouette"]
    E --> F["KMeans consensus<br/>+ Misc for outliers"]
    F --> S["Subfolders<br/>where a split is as clear"]
    S --> G["Name folders<br/>YAKE keywords"]
    G --> H["Move or copy<br/>+ undo manifest"]
```

1. **Read.** Text is extracted from the start of each file (PDF, Office, RTF, plain text, code and config, web pages, the names of the files inside a zip or tar archive, an offline Whisper transcription of the first minute of audio and video, in whatever language is spoken, or Tesseract OCR for images and scanned PDFs). A subfolder counts as one document.
2. **Embed.** Each document becomes a vector with [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (multilingual, 512-token window), run by onnxruntime (no PyTorch). The filename's words are repeated in front of the content (`--path-weight`). Vectors are cached, so a document is only embedded once.
3. **Center per language.** Multilingual models still encode *which language* a text is in, strongly enough that a mixed folder would otherwise split by language instead of topic. Each document's language is detected from its stopwords (English, Portuguese, Spanish, French, German, Italian or Dutch), and that language's average vector is subtracted. On the demo's 64 topic texts, agreement with the true topics goes from 0.34 to 1.00. A folder in one language has the folder's average subtracted instead, which sharpens its topics too: on the demo's Portuguese texts alone agreement goes from 0.67 to 0.77, on the English ones from 0.92 to 1.00.
4. **Pick k.** KMeans is run for every k up to `--max-clusters`, and the k with the best silhouette (how much closer documents are to their own cluster than to the next one) wins.
5. **Cluster.** KMeans runs 100 times with that k, each from a different start, and documents end up together as often as those runs put them together. One run alone lands on one of many nearly equally good splits when a folder has little structure: on a real 185-file Downloads, leaving out 5% of the files changed the folders so much that they agreed with the full run's only 0.36 (1 = the same); with the 100 runs, 0.59. A document goes to `Misc` instead if it is unusually far from its cluster's centre, closer to another cluster than to its own, or left alone in a cluster. Then each folder of 12 or more files is clustered the same way, and gets subfolders if that split is at least as clear (by silhouette) as the one that made the folder, with 6+ files in each, up to `--depth` levels. Files that fit no subfolder stay in the folder itself, unless the folder is a mix rather than a topic (far less coherent than the other folders): then its subfolders become top-level folders and the rest goes to `Misc`, instead of sitting under a name that fits none of them. On the demo no folder needs subfolders; capped at 4 folders for its 8 topics, the subfolders bring agreement with the true topics from 0.39 back to 0.91. On a real 185-file Downloads, 3 of 11 folders got two subfolders each (contracts apart from a police report, exams apart from lectures).
6. **Name and move.** Each folder is named from its top YAKE keywords, leaving out those less similar to the folder's content than the average candidate, so an author's name printed on every file doesn't name the folder, and leaving out spoken fillers such as "então", "né" or "gonna", so a folder of recorded talks isn't named after them. Files are moved (or copied, with `--copy`), and every move is recorded in a manifest that `--undo` replays in reverse.

### Seeing a run: `--report`

`--report DIR` saves three charts of a run. The ones below are the demo run (`organize-files examples/demo --dry-run --report docs/img`).

**Document map.** Every dot is a file, placed so that files with similar content sit close together (a t-SNE projection of the embeddings). The shaded outlines and labels are the folders the tool created. Hollow dots went to `Misc`.

![Document map](docs/img/map.png)

**Choosing k.** Each panel marks the k at its peak: the sharpest bend of the inertia curve (elbow), the best silhouette, and the best Davies-Bouldin score (its axis is flipped because lower is better). Silhouette decides; here the three say 4, 10 and 10, so k = 10 (two of the ten hold a single file, which goes to `Misc`: hence eight folders). It used to be the median of the three, but then two low votes win: on 134 real PDFs elbow said 3 and Davies-Bouldin 2 against silhouette's 10, which made 3 folders, one of them 61 unrelated files. Silhouette's 10 folders were coherent.

![Choosing the number of folders](docs/img/k_selection.png)

**Similarity.** How alike every pair of files is, sorted by folder. Dark blocks on the diagonal mean a folder's files resemble each other more than files in other folders. `Misc`, at the bottom, has no such block: its files have little in common.

![Similarity heatmap](docs/img/similarity.png)

The demo texts are the opening sections of Wikipedia articles, CC BY-SA 4.0 (see [`examples/ATTRIBUTION.md`](examples/ATTRIBUTION.md)). Their true topics are in [`examples/demo_topics.tsv`](examples/demo_topics.tsv), which the quality test checks against.

### Speed

On a laptop CPU, about 2,000 files (a third of them PDFs) take about 4 minutes, two thirds of it computing the embeddings. Only the first 5,000 characters of each file are read, since the model sees about 512 tokens anyway. With `--verbose` or the default logging, each stage reports its time. Memory grows with the square of the number of entries directly in the folder (a subfolder is one): clustering 10,000 of them peaks at 3.3 GB and takes about 1.5 minutes, on top of reading and embedding.

Embeddings are cached in `~/.cache/file-organizer/embeddings.sqlite` (readable only by you; entries unused for 90 days are dropped; `--no-cache` skips it, deleting the file clears it). A second run on the same folder embeds nothing and doesn't even load the model: on the demo, embedding goes from 8 s to 0 and the whole run takes about 5 s. The same file keeps the text extracted from PDFs and images (parsing and OCR are the slow part of reading), keyed by a hash of each file's bytes, so a moved or renamed file is still found: on 134 real PDFs a second run reads them in 0.1 s instead of 10 s and takes 3 s in all instead of 14. Transcriptions of audio and video are kept too, keyed by each file's size, first and last MiB: on 9 screen recordings a second run takes 1.3 s instead of 16.

The model runs on onnxruntime instead of PyTorch: the same vectors (cosine 1.00000 on every demo document), the same speed, and about 130 MB of dependencies instead of about 900 MB (several GB with PyTorch's default CUDA build). CPU only.

## Installation

**Without Python** (from v0.10.0 on): download the app for your system from the [releases page](https://github.com/RafaelSdeS/File-Organizer/releases) (`file-organizer-linux.tar.gz`, `file-organizer-windows.zip` or `file-organizer-macos.zip`, about 100 MB), unpack it and run `file-organizer` inside. The command line, audio and video transcription and `--report` aren't in it: for those, install it with Python as below. On macOS the app isn't signed: try to open it once, then go to System Settings → Privacy & Security and click Open Anyway (since macOS 15, right-click → Open is no longer enough); it's built for Apple Silicon. On Windows it isn't signed either: if SmartScreen says "Windows protected your PC", choose More info, then Run anyway.

**With Python:** requires Python 3.12+. To use it, install a release with [pipx](https://pipx.pypa.io), which gives the commands an environment of their own (on Debian and Ubuntu a plain `pip install` outside a virtual environment fails with "externally-managed-environment"):

```bash
pipx install "document-analyzer[viz] @ git+https://github.com/RafaelSdeS/File-Organizer@v0.10.0"   # [viz,audio] for audio and video too
```

To work on it, from a checkout, in a virtual environment:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .            # core: adds the organize-files command
pip install -e .[viz]       # + matplotlib, for --report
pip install -e .[audio]     # + faster-whisper/PyAV, for audio and video: tags and transcription
```

Or `pip install -r requirements.txt` for everything, optional dependencies included. Without `[audio]`, audio and video files are clustered by their name (no `ffmpeg` needed either way: PyAV brings its libraries). OCR of images and scanned PDFs needs `tesseract` on `PATH` with its language packs (e.g. `apt install tesseract-ocr tesseract-ocr-por`), and Pillow (part of `[viz]`) for black-and-white "fax mode" scans; without tesseract they are clustered by name, and the log says how many PDFs had no text. The embedding model (~470 MB) downloads on first run, and the speech model (~150 MB) on the first run with audio or video.

## Usage

```bash
organize-files ~/Downloads --dry-run      # preview only
organize-files ~/Downloads                # asks before moving
organize-files --ui                       # the same, in a window (or just run file-organizer)
organize-files ~/Downloads --into ~/Documents   # file into the folders you already have
organize-files --history                  # past runs, each with its undo command
organize-files --undo ~/Downloads/.file_organizer_manifest_<timestamp>.json
```

(Without installing, use `python -m src.document_analyzer.main` instead of `organize-files`.)

| Flag | What it does |
|---|---|
| `path` | Folder to organize (prompted if omitted) |
| `--lang CODES` | `auto` (default) detects each file's language among en, pt, es, fr, de, it and nl. A comma-separated list (`pt`, `pt,en`) restricts detection to those. The language of speech in audio and video is detected per file; a single code (`--lang pt`) is used instead, which helps very short clips |
| `--dry-run` | Show the proposed folders without touching anything |
| `-y, --yes` | Skip the confirmation prompt |
| `--target-dir DIR` | Put the organized folders here instead of in place |
| `--copy` | Copy instead of move; originals stay where they are |
| `--undo MANIFEST` | Revert a previous run (`--undo last`: the newest one not yet undone). Moved files go back, copies are deleted (never the last copy, nor one edited since), and the emptied folders and the manifest are removed |
| `--history` | List past runs, newest first, with the command to undo each one (kept in `~/.local/state/file-organizer/history.jsonl`) |
| `--ui` | Open the app to analyze, review, edit and apply (see below); `file-organizer` does the same |
| `--theme auto\|light\|dark` | The app's colours; `auto` (default) follows the system |
| `--into DIR` | File documents into the subfolders `DIR` already has, when they fit; the rest get new folders in `DIR` |
| `--plan FILE` / `--apply FILE` | Write the proposal as an editable text file instead of moving; apply a (hand-edited) plan |
| `--depth N` | Most folder levels: a folder gets subfolders only where they are as clear a split as the level above (default `3`; `1` = no subfolders) |
| `--llm-names MODEL` | Name folders with a model on a local [Ollama](https://ollama.com) server, one request per folder (default off: keyword names). With `qwen2.5:1.5b`, 7 of the demo's 10 names were better than the keyword ones of v0.4.1 (`Classical_Music` for `Bach_bio_piano`) and 2 worse |
| `--no-cache` | Don't read or write the cache (embeddings, and the text of PDFs, images, audio and video) |
| `--report DIR` | Save the three charts above for this run (needs `[viz]`) |
| `--misc-threshold N` | Send to `Misc` documents more than mean + N std from their cluster centre, closer to another cluster, or alone in one; `0` disables `Misc` (default `2.0`) |
| `--max-clusters N` | Largest k to consider at each level (default `10`): more than that is left to subfolders |
| `--folders N` | Make exactly N folders instead of picking k, with no `Misc` (with `--into`: N new folders). Also a field in the app |
| `--folders "A, B, C"` | Use these folders: the documents (with `--into`, those that fit none of your folders) are grouped into that many, and each group gets the name nearest it |
| `--min-files N` | Send to `Misc` the files of folders smaller than N (default `2`: no one-file folders) |
| `--spaced-names` | `Solar system` instead of `Solar_system` for the folders it names |
| `--path-weight N` | Times the filename is repeated before the content (default `2`) |
| `--keyword-ngram N` / `--keyword-count N` | YAKE keyword length / how many to extract; the top 2 name the folder (defaults `2` / `5`) |
| `--exclude PATTERN` | Glob to skip, repeatable (`--exclude '*.log'`) |
| `--include-all` | Don't skip hidden entries, `__pycache__` or `node_modules` |
| `--verbose` / `--quiet` | DEBUG / WARNING logging (default INFO, which also shows progress lines and stage timings) |
| `--version` | Print the installed version |

**Safety.** Nothing moves without confirmation (or `-y`). An existing file is never overwritten. Folders created by a previous run are marked and skipped on the next run. Every run writes an undo manifest and a line in the history, even one cut short by Ctrl-C or an error. Files that contain a CPF (check digits verified) or a card number (Luhn) are flagged in the output, the plan and the app, so you know where your ID scans ended up. They are only flagged, never moved on that basis.

**Network.** After the first run, nothing goes over the network. The embedding model (~470 MB) is downloaded from huggingface.co once, pinned to a fixed revision; every later run loads it from the local cache without even checking for updates. The speech model ([`faster-whisper-base`](https://huggingface.co/Systran/faster-whisper-base), ~150 MB, also pinned) is downloaded the same way, once, and only if you organize audio or video. This is tested, not just promised: `tests/test_quality.py` blocks and records every non-loopback connection and DNS lookup while it builds the analyzer and organizes the demo, and fails if anything tried. The app opens no network port at all, and `--llm-names` talks only to 127.0.0.1:11434, never through a proxy.

### The app: `file-organizer`

![The app on the demo folder](docs/img/app.png)

`file-organizer` (or `organize-files --ui`, or `organize-files ~/Downloads --ui` to start analyzing right away) opens a window. Choose a folder and the analysis starts; "Options" has `--into` and the number (or names) of folders. The proposal comes back as a list of folders and, below it, a map of blocks: one per file, sized by bytes and grouped by folder, in a darker blue the better the file fits its folder. Amber marks the files worth a look (they also come first in each folder), and a red edge the ones with a CPF or card number. The "Similarity" map places the files by content instead.

Drag files onto another folder, or right-click for Move to, Open file, Rename, Split and New folder (also in the bar above the list). Double-click a file to open it, a folder to rename it. The panel on the right shows the start of the selected file's text. The buttons next to "Number of folders" try another of the suggested numbers. The Apply button says what it will do ("Move 68 files"), and History lists past runs with an Undo button.

Light or dark follows the system (Windows, macOS, GNOME, KDE), or set `--theme light` / `--theme dark` (or `theme = "dark"` in the config file). The button in the corner switches it, and the app remembers the choice until you switch again (`--theme` and the config file still win; delete `~/.local/state/file-organizer/theme` to follow the system again). The window speaks Portuguese on a Portuguese system, and the flags and the config file apply to it as to the command line.

It's tkinter, which comes with Python (on Debian/Ubuntu: `sudo apt install python3-tk`), so nothing else to install and no port or browser involved. On Windows `file-organizer` opens without a console window. On Linux, these put it in the applications menu, with its icon:

```bash
install -D examples/file-organizer.desktop -t ~/.local/share/applications/
install -D docs/logo.svg ~/.local/share/icons/hicolor/scalable/apps/file-organizer.svg
```

### Your own folders: `--into`

`organize-files ~/Downloads --into ~/Documents` files each new document into the existing subfolder of `~/Documents` it resembles. "Resembles" means it is no farther from that folder's average than that folder's own files usually are from the average of the others (the same rule, and `--misc-threshold`, as `Misc`): with 1-2 files held out of each topic of the demo, 30 of 32 and 64 of 64 went back to their folder, and none of its one-offs went anywhere. Documents that fit nowhere get new folders, as usual. Your folders are the training data: move a misfiled document by hand, and the next run takes that into account. To run it regularly, a cron job is enough (`crontab -e`), and `organize-files --undo last` reverts the latest run:

```
0 9 * * * organize-files ~/Downloads --into ~/Documents -y --quiet
```

### Editing the plan

```bash
organize-files ~/Downloads --plan plan.txt   # writes the proposal, moves nothing
$EDITOR plan.txt                            # rename [folders], move or delete lines
organize-files --apply plan.txt             # moves as written (no model needed)
```

Each line is `similarity<TAB>file`, lowest first within a folder. An applied plan is checked first: folder names must stay inside the target, and every file must be in the source folder and listed once.

### Saved defaults

Every flag except `--dry-run`, `-y`, `--undo`, `--history`, `--version`, `--report`, `--plan`, `--apply` and `--ui` can be set in `~/.config/file-organizer.toml` (dashes become underscores). Flags on the command line still win:

```toml
lang = "pt,en"        # restrict detection; the default is "auto"
max_clusters = 12
misc_threshold = 2.5
copy = true
exclude = ["*.log", "tmp_*"]
```

### Python API

```python
from document_analyzer import DocumentAnalyzer
from document_analyzer.organize import organize_files

analyzer = DocumentAnalyzer()  # same knobs as the CLI flags, e.g. lang="pt,en", depth=2
folders = analyzer.analyze_directory("/path/to/documents")  # {folder: [files]}; into="/path" for --into
analyzer.last_run["scores"]     # {file: similarity to its folder}
analyzer.last_run["sensitive"]  # {file: ["cpf", "card"]}
manifest = organize_files(folders, source_dir="/path/to/documents",
                          target_dir="/path/to/organized", copy=False)
```

`organize_files` (in `document_analyzer.organize`) needs no model and returns the manifest path that `undo_organize` takes. `analyze_directory` raises `ValueError`, `FileNotFoundError` or `PermissionError` for a bad path, and `RuntimeError` if embedding or clustering fails. A file that can't be read is logged and still clustered by its name.

## Development

```bash
python -m unittest discover tests                    # unit tests (model mocked, ~6 s)
RUN_QUALITY=1 python -m unittest tests.test_quality  # real model on examples/demo
```

CI runs the unit tests on Linux, Windows and macOS, and the quality test in a separate job.

## License

[MIT](LICENSE). The demo texts in `examples/demo/` are CC BY-SA 4.0. See [`examples/ATTRIBUTION.md`](examples/ATTRIBUTION.md).
