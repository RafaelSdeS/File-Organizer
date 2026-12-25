# TODO

Project identity, and the constraint every item below must respect: **this is a
local file organizer.** All processing (reading files, embedding, clustering,
moving files) happens on the user's machine. Nothing about a user's files or
folder contents gets sent to a server. The only network calls that exist today
are one-time model downloads (the embedding and speech models from Hugging
Face, both pinned to a revision) that are cached locally after first
use — that's fine, it stays "local" after that. Any future feature that would
mean uploading file contents/paths anywhere is out of scope; don't propose it.

Priority order: **Critical** (can silently destroy or lose user data / crash)
→ **Correctness** (produces wrong results, no data loss) → **Features** →
**Housekeeping**.

## Critical — data loss / crash risks

- [x] **File moves silently overwrite existing files on Linux/Mac.**
      Verified: `shutil.move` on POSIX uses `os.rename`, which clobbers an
      existing destination with zero error and zero warning. The
      `except FileExistsError` handler in `organize_files`
      (`src/document_analyzer/analyzer.py`) is dead code on POSIX — it only
      fires on Windows. Concrete failure: two files named the same thing land in
      the same cluster folder (or you run the tool twice), and the second move
      **silently destroys** the first file's content. Fix: check
      `os.path.exists(destination_path)` before calling `shutil.move` and skip
      (or rename with a suffix) instead of relying on an exception that mostly
      doesn't fire.

- [x] **No undo for a destructive operation.** `organize_files` moves files
      with no record of where they came from. One typo'd `--target-dir` or an
      unwanted clustering result and there's no way back except manually
      reconstructing the original layout. Write a manifest (JSON: original path
      → new path) next to the run, and add an `organize-files --undo <manifest>`
      path that moves everything back.

- [x] **Symlink cycles crash `_analyze_folder`.** Verified: a symlinked
      directory pointing back at an ancestor causes unbounded recursion (tested
      — it recurses forever until Python hits `RecursionError`). `entry.is_dir()`
      follows symlinks by default. Fix: either skip symlinked directories
      entirely (`entry.is_dir(follow_symlinks=False)` check) or track visited
      real paths (`os.path.realpath`) and stop recursing on repeats.

- [x] **Re-running on an already-organized directory reprocesses its own
      output.** Nothing distinguishes a `Cluster_X` folder created by a previous
      run from a real subfolder — running the tool twice on the same directory
      clusters the previous run's output folders as if they were fresh
      documents. At minimum this should be documented; ideally the tool detects
      and skips folders it created itself (e.g. a marker file dropped in each
      cluster folder on creation).

- [x] **Gaps in "never overwrites" and undo (2026-12-19).**
      - The manifest was written after the last move: Ctrl-C (a
        KeyboardInterrupt, not caught per file), an error or a killed app
        left the files already moved with no manifest and no `--undo`. Now
        written in a `finally`. A SIGKILL or power loss mid-run still loses
        it (`ponytail:` note in `organize_files`).
      - Undo of `--copy` deleted a copy the user had edited since. Now only
        an unchanged copy goes (`_unchanged`: `filecmp`, stat first since
        copy2 keeps mtimes; subfolders compared whole).
      - `exists` let a dangling symlink at the destination be replaced (and
        copy2 write through it): `lexists`. Two runs into one target in the
        same second wrote the same manifest name: `mkstemp`.
      - The app moved files on the Tk thread: a long `--copy` froze the
        window. Now `_background(daemon=False)`, so closing the window lets
        the move finish; the status says how many of the files moved, and a
        failed or partial undo says so in the window (it pointed to "the
        log", which a menu launch or Windows doesn't show).
- [x] **Second pass (2026-12-19).**
      - A SIGKILL skips the `finally` that wrote the manifest. Now one
        flushed JSON line per move (`read_manifest` reads the old JSON lists
        too); the history gets a line at the first move (so `--undo last`
        finds a run that never ended) and one at the end, and
        `read_history` keeps one entry per manifest.
      - The app's Undo ran on the Tk thread: now `_background(daemon=False)`
        like Apply.
      - The map of a real 185-entry Downloads was unreadable: Misc's 22
        names covered the folders' labels. Misc's files are named only when
        there are 8 or fewer (`MISC_LABELS`).
      - Memory, never measured past 2,000 entries. Synthetic embeddings,
        the clustering stage alone: 2,000 entries 0.36 GB / 31 s, 5,000
        1.0 GB / 54 s, 10,000 3.3 GB / 96 s (~12 GB at 20,000, by n^2). The
        rule set before measuring was "change it if 10,000 passes 4 GB", so
        no change; the uint8 fix is in the `ponytail:` note of
        `_consensus_labels`.
      - A top-level folder that was a mix kept its subfolders under a name
        fitting none of them ("Define_acer" on a real Downloads, its three
        parts far apart on the map). Its coherence (mean cosine to centre)
        was 0.35 against a cut of 0.40 (mean - std over the top level, the
        app's "doubtful" rule); the good parents 0.44-0.47. Rule set before
        measuring: hand the subfolders up only if the cut separates them.
        It did, so `_organize_clusters` does: Downloads' Define_acer became
        Chaves_arquivo (13) and Experiential_learning_lab (7), Misc 22 ->
        29; the demo capped at 4 folders lost its economics + ML parent,
        ARI unchanged at 0.917; the default demo has no subfolders.

## Correctness

- [x] **Off-by-one in cluster-count search.** `_find_optimal_clusters`
      (`analyzer.py:197`) builds `K = range(2, min(len(embeddings), max_k))`
      (`analyzer.py:205`) — `range` excludes its upper bound, so with the
      default `max_clusters=10` the search only ever tests k=2..9, never k=10.
      `--max-clusters` doesn't actually mean what its `--help` text says. Fix:
      `range(2, min(len(embeddings), max_k) + 1)`, then add a test asserting the
      configured max is reachable.

- [x] **No noise filtering when scanning.** `analyze_directory` and
      `_analyze_folder` process every `os.scandir` entry, including dotfiles,
      `.git/`, `__pycache__/`, `node_modules/`, `.DS_Store`, etc. Pointing this
      at a real project directory embeds and clusters junk. Add a default skip
      list (hidden entries + a short list of known noise directory names),
      overridable via a CLI flag.

## Clustering quality (unrelated files landing in the same folder)

- [x] **English-only embedding model.** `all-MiniLM-L6-v2` gave non-English
      documents near-random vectors, so KMeans was clustering noise. Swapped
      for a multilingual model.
- [x] **128-token context window.** `paraphrase-multilingual-MiniLM-L12-v2`
      truncates at 128 tokens — short enough that every letterheaded PDF
      (institution header, CNPJ, address) embedded to the same boilerplate and
      collapsed into one 40-file cluster. Now `intfloat/multilingual-e5-small`
      (512 tokens, same download size), with the `"query: "` prefix its card
      specifies for clustering.
- [x] **Embeddings weren't normalized.** KMeans minimizes Euclidean distance;
      these embeddings encode similarity as cosine, so vector magnitude
      (roughly, document length) was acting as a clustering feature.
      `normalize_embeddings=True`.
- [x] **Cluster-count vote was a coin flip.** `Counter.most_common(1)` over
      three *distinct* candidates returns whichever was inserted first
      (silhouette), never a real majority — and silhouette on one dense blob
      plus a few outliers always votes for a tiny k. Now `np.median`, which
      still returns the majority whenever two of the three agree.
- [x] **YAKE was hardcoded to `lan="en"`,** so in a Portuguese directory the
      stopwords (`de`, `do`, `para`) became folder names. `--lang`, accepting
      a comma-separated list (`pt,en`) for mixed directories.
- [x] **Folder names repeated themselves** (`Engenharia_eletrica_energia_eletrica`)
      — YAKE's top keywords overlap constantly. `_folder_name` drops words the
      top-2 share.
- [x] **`path_weight` repetitions weren't separated** — `str(path) * 2` gives
      `"a.pdfa.pdf"`, one unknown token, so filename weighting added noise
      rather than weight.
- [ ] **Chunk and mean-pool instead of truncating at 512.** The next lever if
      clusters are still too coarse: embed each document in chunks and average,
      so page 3 counts as much as the letterhead. Real work, not tuning — only
      do it if 512 tokens measurably isn't enough. Measured 2026-12-11 on 134
      real PDFs (syllabi, forms, exams, letterheaded documents): not needed.
      The coarse result there (3 folders) came from the k vote, not the
      embeddings - with k=10 the folders were coherent.
- [ ] **Strip shared boilerplate before embedding.** The letterheads are
      near-identical across editais; IDF would kill them, dense embeddings
      won't. Pairs with the item above; same "only if needed" caveat, and the
      same 2026-12-11 measurement says not needed yet.
- [x] **An outlier/`Misc` bucket.** KMeans forces every file into a cluster, so
      a one-off (a single `Currículo`) always gets glued to its nearest
      neighbours. Distance to centroid > mean + `--misc-threshold` std → `Misc`
      (global z-score; per-cluster thresholds if spreads differ a lot). On the
      demo it catches both one-offs plus one false positive (`bolsa de valores`).
- [x] **Elbow vote was wrong.** `K[np.argmin(second_derivative)]` picked the
      *flattest* stretch of the inertia curve and was off by one; the elbow is
      `K[argmax + 1]` (`_elbow_k`). One of the three k votes was near-random.
- [x] **pt+en folders clustered by language, not topic.** Found with
      `--report` on `examples/demo` (6 topics, mixed pt/en): k=2, one folder per
      language. e5 still encodes which language a text is in more strongly
      than its topic (same-language ~0.85 cosine vs ~0.78 across). Tested
      (adjusted Rand vs true topics at k=6): e5 raw 0.31, **e5 + per-language
      centering 0.91**, paraphrase-multilingual-MiniLM 1.00 (but 128 tokens, see
      above), LaBSE 0.85 (1.8 GB). Kept e5; with several `--lang` codes each
      document's language is detected from stopwords and its language mean
      subtracted (`_center_by_language`). On a real 32-file pt/en folder this
      went from 3 folders (one holding 21 unrelated files) to 9 coherent ones.
- [x] **Filename extension and separators leaked into embeddings and folder
      names** (`Eduardo_gomes_feijoada.txt`). `create_weighted_text` now uses
      the name's words: `receita_pao-de.queijo.txt` → `receita pao de queijo`.
- [ ] **Better folder names.** YAKE on a cluster's concatenated text favours
      one document's frequent phrase (`Bach_bio_piano`, `Buenos_aires_city`).
      Tried for v0.2.0 on the same clusters (demo + a real 32-file folder),
      none consistently better, so YAKE stays - don't re-try these without a
      new idea:
      - class-based TF-IDF: `Piano_musical`, `Tokyo_aires`; on real PDFs it
        surfaces extraction garbage (`Tensªo_vocœ`, `Oes_equa`);
      - share-of-files × rarity across clusters: generic words
        (`Envolve_jogadores`, `Eficaz_virus`);
      - YAKE candidates re-ranked by share of files: better on some demo
        folders (`Music_musical`, `Inflação_central_bank`), worse on real ones
        (`Brazil_tools`);
      - filename repeated once instead of twice: changes 3 of 18 names, a wash.
      The real limits are noisy PDF text and that a good name is a summary.
      Seen on 134 real PDFs (2026-12-11): names of people from signatures
      (`Amadeu_paz_adriano` for insurance papers) - see 2026-12-17 below; and LaTeX
      PDFs' spacing accents (`Oes_diferenciais`, `Circuitos_el´etricos`) -
      fixed: `utils._join_spacing_accents`, and `_folder_name` compares words
      without accents (`Circuitos_eletricos_elétricos` -> `Circuitos_eletricos`).
      2026-12-17, on 438 real documents (a flat copy of every PDF/Office
      file in ~/Downloads and ~/Documents, 11 folders) and the demo, same
      folders either way, only names change:
      - YAKE's 5 candidates **re-ranked** by cosine to the cluster centre:
        fixed the person name (`Correct_terms_thørväld_group`, the ACM
        template's fictional author -> `Paper_acm`), but the demo got
        `Stock_exchanges_exchange` and `Queijo_feijoada`. Rejected.
      - Candidates less similar than their **average dropped**, YAKE's
        order kept - ships (`_cluster_name`): `Acm_paper`, `Aula_cos` ->
        `Informática_aplicada`, `Dsp_gops` -> `Gops_winograd`,
        `Circuitos_elétricos_aula_referências` -> `Circuitos_elétricos`;
        worse: `United_nations_office` -> `Sahel_states_sahelian`, and a
        letterhead's city joins `Habilitação_engenharia_porto_alegre`. Demo:
        `Bach_bio_piano` -> `Piano_orquestra`, `Acarajé_brasil` ->
        `Acarajé_feijoada`, the rest a wash (`Solar_system_jupiter`). Naming
        5.3 -> 6.6 s on the 438 (the keywords' embeddings; cached after).
- [x] **Calinski-Harabasz voted k=2 on nearly every real folder**, so the
      median collapsed to min(elbow, silhouette). It bit on the 68-file demo:
      k=4, adjusted Rand 0.35. Swapped for Davies-Bouldin (lower = better):
      k=10, ARI 0.85; the 32-file personal test folder chose k=9 either way.
- [x] **Davies-Bouldin then did the same on real PDFs** (2026-12-11): on 134
      PDFs from ~/Downloads it voted 2 and elbow 3 against silhouette's 10, so
      the median made 3 folders, one of 61 unrelated files. k is now
      silhouette alone (the other votes stay in `--report`). Measured at
      max_k 10: PDFs 3 -> 10 coherent folders; demo unchanged (k=10, ARI
      0.90); 1,971 license texts unchanged (all three voted 3); median of
      elbow + silhouette gave 6 and demo ARI 0.79. Silhouette was still rising
      at 10 on the PDFs, and with max_k 20 it took 20 (too fragmented, 21 in
      Misc), so `--max-clusters` stays 10.
- [x] **One-offs got glued to a cluster** (chess and origami joined the two
      football-rules texts). Misc now also takes documents with a negative
      silhouette (closer to another cluster than their own) and any document
      left alone in its cluster (`_misc_labels`). Measured against the
      distance-only rule, per-cluster z-scores and singletons alone: demo
      one-offs caught 2/4 → 3/4 with the same one false positive; on the real
      folder it pulled out exactly the misplaced files. Chess still joins the
      football rules (it *is* about game rules).
- [x] **`--lang auto` is the default.** Without `--lang pt,en` a mixed folder
      still split by language (demo ARI 0.37). Each file's language is now
      detected among en/pt/es/fr/de/it/nl by stopword counts - 88/88 right on
      the demo plus 20 es/fr/de/it/nl excerpts, so plain counting was kept
      over exclusive-stopword or size-normalised scoring (also 88/88). Files
      with no stopwords (bare names) form their own group for centring.
- [x] **Quality regression test** with the real model on the demo
      (`tests/test_quality.py`, `RUN_QUALITY=1`, own CI job with a cached
      model). The unit tests mock the model, so before this the language and
      k-selection bugs only showed up in the charts.
- [x] **Single-language folders, names from speech (2026-12-19).** A folder
      in one language wasn't centred at all, so e5's shared component kept
      every cosine near 0.8: YAKE candidates scored 0.81-0.83 against a
      folder of transcripts, and the naming filter kept noise. Centring on
      the folder's mean: demo's pt files alone ARI 0.667 -> 0.768 (Misc 7 ->
      3), en alone 0.918 -> 1.000, the bilingual demo and a real 185-file
      Downloads folder unchanged (`test_quality.py` now checks both, counting
      each one-off as its own topic: 0.653 -> 0.777 and 0.905 -> 0.989, 0.943
      on CI's Linux runner, so only pt's floor can tell the two apart). Spoken fillers
      missing from YAKE's lists (então, deles, gente, né, gonna...) are
      `SPOKEN_STOPWORDS`, for names only: 9 screen recordings went from
      `Então_básicas_deles` to `Vetor_algoritmos_implementados`, every other
      name kept. Untested fillers of es/fr/de/it/nl were tried and dropped:
      "bueno" took "Buenos" (YAKE strips a final s) out of `Buenos_aires`.
      Tried and rejected, don't retry without new data: re-ranking
      candidates by score in this cluster minus in the others (demo:
      `Copas_libertadores_copa_união`); dropping digits from file-name words
      (moves files: Downloads Misc 31 -> 37); a proper-noun filter
      (`Rua_hugo`, `Piano`). Person names (`Amadeu_paz_adriano`) are left
      to `--llm-names`. (A `--into` measurement first noted here was wrong:
      holding out every 3rd file could take a whole topic out of the
      archive. See the next item.)
- [x] **`--into` that files, unread entries read, automatic subfolders
      (2026-12-19).**
      `--into` refused nearly everything: the spread it compares a new file
      with came from each archive file's distance to a mean that included
      that file - (n-1)/n of the real one. With 1-2 files per topic held out
      of the demo filed by topic (4 splits): 0/32 and 5/64 went back with
      2-3 files a folder in one language, 8/32 and 12/64 with 6-7 a folder in
      both - the same 8/32 at the commit that added `--into` (43834be), so
      its "9 went back" below was never reproducible. Leaving each file out
      (n/(n-1), 1-file folders don't count): 32/32, 62/64, 30/32, 64/64; the
      nearest folder alone was right 95-100% of the time. No one-off joined
      a folder in both languages, but in one language with 2-3 files a
      folder the demo's 2 one-offs did (their distance overlaps the topical
      files'); nearest/second-nearest distance tells them apart (one-offs
      0.94-1.00, topical median 0.82-0.89) - not added on 2-4 one-offs.
      Unread: 53 of a real Downloads' 184 entries had no text. Now read: HTML
      (7, stdlib html.parser), names inside zip/jar/tar (12; raw, they named
      a folder "Utilization.rpt_handoff_hier.rpt", so they go through the
      file-name cleaner), `.ics` events and code/config text (3; a raw .ics
      named a folder "Vevent_begin_dtstart"): 31 of 185 left, 23 images and 5
      scans that need tesseract, 3 empty folders. The new text reshuffled the
      top level of that weakly structured folder (silhouette 0.09): Misc 34 ->
      44, 30 in and 20 out, mostly PDFs the readers didn't touch.
      Subfolders, by default: silhouette kept rising at the 10-folder cap on
      the Downloads, and a higher cap fragments a flat list. Now a folder of
      12+ files is re-clustered and split when its best silhouette is at
      least the level above's, children of 6+ files (with 4 or 5 the demo
      got 1-file subfolders), up to 3 levels. A child with no words of its
      own goes back to the parent, which was named after it (it gave
      `Delf_dalf_ttp/Cluster_0`, `Whatsapp_image/Cluster_1/Cluster_1`).
      Demo, demo pt-only/en-only and Kooha: unchanged, no subfolders; demo
      capped at 4 folders: ARI 0.388 -> 0.779 (0.630 on CI's Linux runner,
      where one 14-file folder didn't split), at 3: 0.296 -> 0.688;
      Downloads: 3 of 11 folders split in two, coherently (contracts vs a
      police report, exams vs lectures, curricula vs certificates); run time
      the same (5.5 s). Accepted: Kooha's `11-20-16` (a QuickSort talk) in
      Misc since v0.7.0's centring - 0.955 from its centre against a 0.947
      cutoff with 9 files; leaving it out of the mean doesn't change that.
- [x] **The top level of a weakly structured folder was unstable
      (2026-12-19).** Dropping 4 junk OCR texts from a real 185-entry
      Downloads moved k from 10 to 9 and made a mixed 15-file folder. Measured
      by leaving a random 5% of entries out (10 runs) and comparing the top
      level with the full run's (adjusted Rand, Misc as a folder): Downloads
      0.36 (min 0.29), a 165-file mix of 18 projects from ~/Documents 0.35
      (ARI 0.27 against the project each file came from), the demo 0.91.
      Changing only KMeans' seed on the Downloads: 0.31-0.43. So it is not k:
      9 of 10 perturbed runs picked the same k=10 and still agreed only 0.36.
      Silhouette 0.07: many partitions are about as good, and KMeans lands on
      a different one each time. Tried, none reached the +0.10 asked of it
      without costing the demo more than 0.02 (Downloads stability; demo /
      pt / en ARI; base 0.362; 0.900 / 0.768 / 1.000):
      `n_init` 10 -> 50: 0.414; 0.958 / 0.814 / 0.954 (the mix 0.27 -> 0.32,
      but Misc 18 -> 36 on the Downloads). Smallest k within 0.005 / 0.01 of
      the best silhouette: 0.400 / 0.401; demo 0.887, en 0.947. k most
      stable over 80% subsamples, among those within 0.01: 0.393; en 0.954.
      A top-level folder with a mean silhouette <= 0 to Misc: no-op (none
      has one; the mixed folder's is slightly positive). Capped demo (0.789)
      and Kooha unchanged in all. Fixed by a consensus of 100 one-start
      KMeans runs (`_consensus_labels`: average linkage on how often each
      pair was apart, cut at the picked k), asked the same plus Misc at most
      1.5x: Downloads 0.36 -> 0.59 (min 0.29 -> 0.50), the mix 0.35 -> 0.67
      and its ARI 0.27 -> 0.37, Misc 18 -> 22 and 31 -> 19; demo 0.90 ->
      0.91, pt 0.77 -> 0.90, en 1.00, capped 0.79 -> 0.91; Kooha unchanged;
      3.7 -> 4.1 s. 50 runs passed with seeds 42000-42049 (0.64, Misc 14)
      but not with 0-49 (Misc 28): over 5 seed sets its Misc was 14-28,
      100 runs' 13-22. 20 runs: 0.52, Misc 28. Cut at "together in most
      runs" instead of at k: 0.59 (0.58 with 80% subsamples), but Misc
      50-53 and the mix's ARI 0.22-0.24. `--into` was already stable (it
      files by distance to the user's own folders).

## Features (local-only, keep them lightweight — stdlib/already-installed deps first)

- [x] **Undo/manifest support** — `--undo` done (see Critical above), and
      `--history` lists past runs from a central log
      (`~/.local/state/file-organizer/history.jsonl`) with each undo command.
- [x] **`--version`**, package at 0.10.0, GitHub release `v0.10.0`.
- [x] **Scale.** Reading capped at `READ_CHARS` (5000; the model only sees
      ~512 tokens anyway), silhouette sampled above 2000 files, per-stage
      timings in the INFO log. Numbers in the README.
- [x] **`--exclude` pattern(s)** for the noise-filtering item above, for
      cases the default skip list doesn't cover.
- [x] **`--verbose`/`--quiet`** — logging level is hardcoded to `INFO` in
      `main.py`; no way to get `DEBUG` detail or quiet it down for scripting.
- [x] **A saved-defaults config file** (e.g. `~/.config/file-organizer.toml`,
      stdlib `tomllib` — Python 3.11+, already a floor we could require) so
      people don't retype `--path-weight`/`--max-clusters`/etc. every run.
      `requires-python` now `>=3.12` (numpy 2.5 has no 3.11 wheels).
- [x] **More readable formats** — `.md`/`.csv` (plain text), `.pptx`/`.odt`
      (zip + XML, same reader as `.docx`: `_read_zipped_xml`), `.xlsx` (same
      reader) and `.rtf` (a ~30-line stdlib reader, `_rtf_to_text`).
- [x] **`--copy`** — copy instead of move; undo deletes the copies, never the
      last one.
- [x] **`--report DIR`** — document map, k-selection and similarity charts
      (`report.py`, matplotlib as the `[viz]` extra). Also what found the two
      clustering bugs above.
- [x] **Progress bar** on embedding (hidden under `--quiet`). Now progress lines (2026-12-11), which the app can show.
- [x] **Undo cleans up** the emptied cluster folders and the manifest.
- [x] **Vosk**: models in `~/.cache/vosk` (were re-downloaded after every
      reboot from the temp dir); transcription language follows `--lang`.
- [x] **Video, and speech in any language** (2026-12-19). Vosk had a
      model per language and, under `--lang auto`, transcribed everything as
      English (Portuguese screen recordings came out as English words); it
      also needed the `ffmpeg` binary and had no release since 2022. Now
      faster-whisper (`Systran/faster-whisper-base`, int8, pinned) detects
      the language per file, PyAV decodes only the first 60 s of the sound
      track (so video is just more extensions in `AUDIO_FILES`), and its
      tags replace tinytag. On 9 Kooha WebM recordings (4 s to 12 min, pt):
      8 detected as pt (p 0.63-0.99), 0.5-2.1 s each, peak 765 MB; the 9th,
      a 9 s microphone test, came out as English (p 0.31), which a single
      `--lang pt` fixes. `tiny` was no faster and worse (es for a pt clip).
      The dry run split them right: 5 talk recordings vs 4 microphone tests.
      Follow-ups (v0.7.0): `temperature=0`, since the default fallback
      re-samples hard audio and gave the 9 s test 4 different texts in 4
      runs; transcriptions in the text cache, keyed by size + first and last
      MiB + model revision, seconds, language and `AUDIO_AVAILABLE` (hashing
      a whole 2 GB video costs more than transcribing it): Kooha's second run
      1.3 s instead of 16; the app's preview shows the text read during the
      analysis instead of transcribing again on the Tk thread.
- [x] **Quality of life (2026-11-20)**: `--folders N` (exactly N, no Misc)
      or `--folders "A, B"` (each document to the nearest name), also a UI
      field; `--undo last`; `--min-files N`; `--spaced-names`; files sharing
      a stem stay together; cron example in the README. UI: suggested
      numbers of folders as buttons, file preview, Split a folder, stage
      progress, Portuguese for a pt browser.
- [x] **Measured `--folders "names"` on the demo** (8 topic names vs
      `examples/demo_topics.tsv`, the 64 topic texts): each document to its
      nearest name got ARI 1.00 with English names but 0.75 with Portuguese
      ones (uncentred vectors carry the language); KMeans with k = len(names)
      + clusters matched to names (`linear_sum_assignment`) got 0.89 (95%
      under the right name) in both - that's what ships.
- [x] **Text cache for PDFs and images** (2026-12-11). Measured first: on a
      re-run, reading was 13.8 of 20 s on 134 real PDFs but 6.6 of 121 s on
      1,971 plain-text license files, so only the slow readers (pypdf, OCR)
      are cached: text in the same sqlite file as the vectors (0600, 90 days,
      `--no-cache`), keyed by the sha256 of the file's bytes. On the PDFs:
      reading 10.0 s -> 0.1 s, the whole re-run 14.4 s -> 3.0 s. Matters most
      for `--into` from cron, which reads the whole archive every run.
- Measured, not changed (2026-12-11): **picking k and naming on big
  folders.** A first re-run on 1,971 license texts said k 56 s and names
  46 s, but that run shared the CPU; alone and cached it is 28 s in all:
  k 11 s, names 14 s. `n_init="auto"` cut k to 2 s but changed the demo's
  k (10 -> 8, ARI 0.899 -> 0.892) and the PDFs' (9 -> 10). Giving YAKE only
  the 50 files nearest each cluster's centre cut names to 3 s and kept
  every demo and PDF name, but renamed the 468-file license folder
  (`Public_license_implied_warranties` -> `Software_copyright_notice`), not
  clearly better. ~11 s on 2,000 files isn't worth either; revisit if
  someone runs 10,000+.
- [x] **Native desktop app** (decided 2026-12-11; replaces the web page).
      tkinter, which comes with Python: no new dependency (PySide6 would be
      bigger than the rest of the project; pywebview would still be a page).
      `src/document_analyzer/app.py`, opened by `organize-files --ui` or the
      `file-organizer` gui-script (no console on Windows), plus
      `examples/file-organizer.desktop`. Same features as the page had;
      no port is opened any more. Embedding progress is now INFO lines at
      each tenth (`Embedded N of M...`) instead of a tqdm bar, so the app's
      status line shows it. Standalone executables (PyInstaller): only if
      pip isn't enough.
- [x] **App look** (2026-12-11, after a first try of the plain one): our
      own light/dark theme on ttk's clam (same on every OS; dark follows
      the system, `--theme`), steps 1-2-3, a welcome card, drag files onto
      folders, right-click menu, fit bars in the list, and a WizTree-like
      map of blocks (squarified treemap by bytes) beside the t-SNE dots.
      Still open: dropping files from the file manager onto the window
      (Tk needs `tkdnd`, a new dependency; the folder picker covers it).
      Done 2026-12-17: the theme picked with the button is remembered
      (`~/.local/state/file-organizer/theme`; `--theme`/config still win),
      and on KDE dark follows `kdeglobals`' window colour, not the scheme's
      name.
- Not doing: grouping numbered series (`aula01..aula12`) — no folder has
  shown them split yet; CLI messages in Portuguese — the README is English.

## Roadmap: why use this over an LLM-per-file sorter (plan of 2026-11-19)

The local competitors (Local-File-Organizer, AI File Sorter, LlamaFS,
SlothSort...) ask an LLM about each file: a 2-7 GB model, generic
categories, several with cloud fallbacks. 1,000 files would take one 8 to
15 minutes on a laptop GPU and 4 to 5 hours without it (from the benchmark
below). This one sees the whole collection, runs on a CPU in minutes and
measures its own quality.
The items below make "local, provable, learns from your folders" visible.
No new pip dependency in any of them (the ONNX switch replaces two).

- [x] **Shared helpers** `_read_content`, `_embed`, `_cluster` (the read
      dispatch was duplicated in `analyze_directory` and `_analyze_folder`).
- [x] **Provably offline.** Every run used to send a request to
      huggingface.co (hub checks for updates unless `local_files_only`;
      measured: the old call retried huggingface.co a dozen times under the
      guard). Model pinned to a revision, loaded from cache, download only
      when missing; `test_quality.py` blocks and records network access.
- [x] **Embedding cache** (sqlite3, key = sha256(revision + embedded text),
      0600, rows unseen for 90 days pruned, `--no-cache`). Demo re-run:
      embedding 7.6 s → 0, and the model isn't even loaded (lazy `model`).
- [x] **Editable plan** `--plan FILE` / `--apply FILE`, per-file score
      (cosine to its folder's centroid, weakest first), shared validator for
      user-typed folder/file names. Verified end to end: rename in the
      file → apply → undo.
- [x] **Local web UI** `--ui` (replaced by the native app on 2026-12-11) (stdlib `http.server` on 127.0.0.1, token in
      the URL fragment + Host check, strict CSP, single `ui.html` with no
      external URL): analyze, move via a per-file `<select>`, rename, map,
      apply, history, undo. Checked in headless Chromium at desktop and phone
      width (console clean); API driven end to end with the real model.
- [x] **`--into DIR`**: file new documents into the folders you already
      have (prototype = mean embedding per folder, same global z-rule as
      Misc); leftovers clustered as usual, < 3 leftovers → Misc. The marker
      is no longer dropped into existing folders. 10 files taken out of an
      organized demo: 9 went back; the miss came from a 1-file folder. (Not
      reproducible: the threshold refused nearly everything until
      2026-12-19, see Clustering quality.)
- [x] **OCR** for scanned PDFs and images via the `tesseract` binary (like
      ffmpeg for audio); the log says how many PDFs have no text layer.
      Checked with a real tesseract 5.5 (conda-forge): an image-only PDF
      with a JPEG page read perfectly, a 1-bit CCITT ("fax mode") one with
      two small errors, a text PNG perfectly, a noise photo -> None; the CPF
      in the OCR text was flagged; 0.3-0.5 s per file with all 7 languages.
      CCITT decoding needs Pillow (comes with `[viz]`); without it OCR of
      that PDF is skipped. JBIG2 untested.
      2026-12-19, tesseract 5.3.4 (apt, por+eng) on a real 185-file
      Downloads: entries without text 31 -> 11, first run 36 s, then 4 s
      from the cache. Moodle screenshots, Pix receipts, an ID card and
      certificates read well; a camera photo and a handwritten scan came
      out as junk ("ne i a a dd dá yO FF") that put the photo among personal
      documents. Word confidence (tsv) splits them: median 35-40 (0-20% of
      words at 60+) for the junk, 91-96 (72-100%) for documents. Now only
      words at 60+ are kept and an image where they are under half is
      noise: 4 junk entries -> no text (11 -> 15), the rest unchanged. The
      certificate's "® . : é |" stays (tesseract was sure of those).
      Removing the junk from 4 files moved that folder's top level from k=10
      to 9 (silhouette 0.071): Misc 46 -> 18, most of it now a mixed folder
      ("Define_acer_wmid") - on weak structure the top level is unstable.
- [x] **Flag sensitive documents** (CPF with check digits, cards with Luhn
      and a 2-6 first digit; not CNPJ - every letterhead has one). Flag only.
- [x] **Folder names from a local LLM**, one call per cluster, Ollama on
      127.0.0.1 only, proxies bypassed, YAKE fallback (`--llm-names MODEL`,
      off by default). Measured with Ollama 0.40 + qwen2.5:1.5b on the demo
      (11 requests, ~13 s): the first prompt gave "StockExch", "WorldCup2022",
      "Bachmusique" and different names every run. Now: a prompt with
      examples and explicit don'ts, temperature 0 + seed (same names every
      run, checked), hyphens count as word breaks (3-word cap), non-Latin
      script -> YAKE's name ("Classical音乐"). Result vs YAKE: 7 of 10 better
      (Classical_Music, Neural_Networks, Astronomy, Brazilian_food...), 2
      worse ("Chess" for 2 football rules + chess; "South_America" for a
      folder with Paris and Tokyo). A bigger model would likely do better
      (unmeasured).
- [x] **Hierarchy** `--depth N`: re-cluster clusters of 20+ files into
      `Parent/Child`; undo cleans up parents too. Tried on 1,970 real
      license texts (`/usr/share/doc/*/copyright`, one folder per package):
      4 min, 1.8 GB peak, 43 s re-run from the cache; 2 top folders with ~10
      subfolders each (`Gnu_lesser`, `Apache_mit`, `Psf_python`...). It
      also showed subfolders repeating their parent
      (`Public_license_general/Public_license_general`): `_folder_name` now
      skips keywords made only of the parent's words, never falls back to
      the unfiltered name.
- [x] **ONNX instead of torch**: `embed.Embedder` (tokenizers +
      onnxruntime on the repo's `onnx/model.onnx`). Cosine 1.00000 vs
      sentence-transformers on every demo doc, same ARI (0.899), same speed
      (39 s vs 39-44 s for 340 texts), peak memory 1.4 GB vs 1.6 GB, deps
      ~130 MB vs ~900 MB. Batch 32 was 15% faster but peaked at 2.9 GB, so
      batch 8. The int8 model was 38% faster but 0.987 cosine: rejected.
      Lost: automatic CUDA (onnxruntime-gpu if ever needed).
- [x] **Benchmark against an LLM-per-file sorter** (2026-12-24), with
      `examples/benchmark_llm.py`: a tie on the demo, ahead on real
      documents. By the rule set before measuring (over 0.05 higher on both
      sets) that is not "groups better" in general, and the README says so.

      | | ours (CPU) | LLM, sees the folders so far (GPU) | LLM, each file alone (GPU) |
      |---|---|---|---|
      | Demo, 68 files: agreement | 0.896 | 0.878 | 0.282 |
      | folders (with one file) | 9 (0) | 18 (8) | 46 (35) |
      | stability | 0.94, 0.90 | 0.88, 0.87 | order can't matter |
      | time | 9 s | 31 s | 31 s |
      | 162 documents: agreement | 0.444 | 0.144 | 0.077 |
      | folders (with one file) | 11 (0) | 26 (7) | 112 (90) |
      | stability | 0.86, 0.74 | 0.16, 0.26 | order can't matter |
      | time | 27 s | 146 s | 139 s |

      - The two stability runs (95% of the files, another order) against the
        documents' topics: ours 0.425 and 0.478, the LLM 0.242 and 0.258.
      - Setup: Qwen3.5-9B Q4 on llama.cpp, all on an RTX 4060 laptop GPU
        (5.4 GB of its 8, 0.7 GB of RAM); ours peaked at 1.6 GB of RAM. Load
        3 to 11 on 20 cores. On the CPU alone the LLM took 14 to 19 s a file
        (4 demo files).
      - The documents: up to 15 (pdf, docx, pptx, odt, rtf, md, txt, html;
        no duplicates) from each project in ~/Documents,
        `random.Random(0).sample` of the sorted paths, the project as the
        topic. The demo was used to tune this tool; these weren't.
      - Limits: one model, one prompt, not changed after seeing scores. The
        LLM tends to group by subject across projects; with the projects
        that share a subject counted as one topic it is 0.39 to 0.23.
      - The first try ran a 16 GB machine out of memory and got other
        programs killed: llama-server keeps past prompts in up to 8 GB of
        RAM unless `--cache-ram 0`.
- [x] **An installer for people without Python** (2026-12-19).
      PyInstaller (one folder, `--windowed`), built by
      `.github/workflows/release.yml` on Linux, Windows and macOS for each
      published release (or by hand: workflow_dispatch) and attached to it.
      App only (no [audio]/[viz]); the model still downloads on first run.
      Built locally in a clean env: 31 s, 246 MB (95 MB as .tar.gz),
      `--version` 0.9.0, and the bundled app analyzed and named the demo
      (YAKE's stopwords made it in via `--collect-data yake`). Windows and
      macOS builds first ran on 2026-12-24 (see Housekeeping). macOS: unsigned,
      arm64 only. Flatpak not done: Linux only and far more work.

## Housekeeping

- [x] **Push the 2 local commits** (`b1369e7`, `21bf3c3` and whatever lands
      after this TODO) — `main` is ahead of `origin/main` and the new
      `.github/workflows/tests.yml` has never actually run, so CI going green is
      unverified, not confirmed.
- [x] **CI never passed** — every run failed at `pip install`: `numpy==2.5.1`
      has no Python 3.11 wheels. CI now on 3.12, CPU-only torch (the PyPI build
      pulled 14 CUDA packages), pip cache. Now also Windows, macOS and
      Python 3.13.
- [x] **PyPDF2 → pypdf** (PyPDF2 is deprecated; same API), and its per-PDF
      "Ignoring wrong pointing object" warnings silenced.
- [x] **Delete or wire in `analyze_document_content`** in `utils.py:116` —
      computes a suggested extraction length but is never called anywhere in the
      pipeline. Dead code; either use it or remove it. Deleted (no caller, no
      stated need to wire it in).
- [x] **Small gaps (2026-12-17)**: the README's Python API example still
      called `analyzer.organize_files` after the `organize.py` split; the
      diagram said three votes pick k (silhouette alone does); CI never
      installed the package (now `pip install .` + `organize-files
      --version`) and skipped the app tests on Linux (now `xvfb-run`; macOS
      and Windows already ran them); tinytag/vosk and the extras pinned.
- [x] **Gaps found 2026-12-19**: Office files were parsed whole before
      `READ_CHARS` cut them (a 170 MB-of-XML xlsx: 5.7 s and 585 MB, now
      0.03 s; `XML_BYTES_PER_CHAR`); the README's `pip install` fails outside
      a venv on Debian/Ubuntu (now pipx); Dependabot alerts and security
      updates were off (on, in the repo settings, no `dependabot.yml`: add
      one for version updates); CI's newest Python
      was 3.13 (now 3.14; no 3.15 wheels of numpy/sklearn/onnxruntime yet).
- [x] **Gaps found 2026-12-19, second pass**: `.github/dependabot.yml`
      (pip + github-actions, weekly; vosk is gone, nothing to ignore);
      pyproject's description still said "AI-powered CLI" (now the app
      too) and had no `[project.urls]`; the README repeated --into's
      "9 of 10 went back", never reproducible (see Clustering quality), and
      no test checked --into's numbers (now
      `test_into_files_held_out_documents_back` in test_quality.py). Not
      renaming the `document-analyzer` distribution: no PyPI release
      planned (decided 2026-12-19).
- [x] **Before v0.10.0 (2026-12-24).**
      - The Windows app could never finish its first run: with no console
        `sys.stderr` is None (the .exe, pythonw), and huggingface_hub's
        progress bar crashed writing to it, before the first file was
        downloaded. The builds only ran `--version`; now each opens the app
        on the demo with no model cached and waits for its 68 vectors. That
        step failed on Windows before the fix in `main()` and passes on the
        three systems after it.
      - pypdf 7.2.0 (GHSA-vxwm-8m4v-3m2w, high) reads 56 of 381 real PDFs
        differently: about 10,000 fewer false line breaks, no file with
        fewer words, 7 with more. Text cache version 3 -> 4. After the
        release, 7.4.2: 41 of 381 differ from 7.2.0, none by OCR, none with
        over 5% fewer words, 2 with over 5% more. Version 4 -> 5.
      - scikit-learn 1.10.0 and numpy 2.5.5: the demo's folders are the
        same. Its agreement is 0.896 with each one-off as its own topic
        (the README's 0.90) and 0.912 with the four as one (the 0.91 in
        the consensus item).
      - tokenizers 1.0 waits for faster-whisper (1.2.1 needs <1).
- [ ] **Move and undo by hand in the Windows .exe.** CI opens it and
      analyzes the demo, but nobody has clicked Apply and Undo there. With
      tesseract installed, see whether a console window flashes for each
      image; if so, `creationflags=subprocess.CREATE_NO_WINDOW` in the two
      `subprocess.run` calls of `utils.py`.
- [x] **The map's t-SNE crawled on a busy machine (2026-12-24).** It used a
      thread per core, and with the CPU taken by other programs those
      threads wait for each other: the app showed "Analyzing" for over 40 s
      on the demo's 68 files. Now one thread (`threadpool_limits` in
      `tsne_xy`, same charts byte for byte). At load ~35 on 20 cores: 68
      files 0.9 s with 1 thread, 2.7 s with 4, over 22 s with 20; 2,000
      files 17 s with 1, over 22 s with 4 or 20. Idle machine not measured.

## Explicitly not doing (considered, rejected — don't re-propose without new info)

- Any cloud/API-based keyword extraction or embeddings — violates the
  local-only constraint this project is built on.
- Duplicate/near-duplicate file detection — no evidence anyone's hit this;
  speculative.
- Sanitizing YAKE-derived folder names against path traversal — tested
  against real YAKE output; its tokenizer already strips `/`, `\`, `:`, so
  this isn't reachable in practice.
