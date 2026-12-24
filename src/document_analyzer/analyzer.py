import os
# Before .embed pulls in huggingface_hub, which reads this at import.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from sklearn.metrics import davies_bouldin_score, silhouette_samples, silhouette_score
import yake
from sklearn.cluster import AgglomerativeClustering, KMeans
from scipy.optimize import linear_sum_assignment  # scipy comes with scikit-learn
import json
import fnmatch
import hashlib
import re
import sqlite3
import time
import unicodedata
import urllib.request
from collections import Counter
from statistics import fmean, pstdev
import numpy as np
import logging

from .embed import Embedder
from .organize import ORGANIZED_MARKER
from . import utils
from .utils import (AUDIO_FILES, IMAGE_FILES, READABLE_FILES, TESSERACT, create_weighted_text, ocr_image, read_audio_metadata,
                    read_file, sensitive_kinds)

logger = logging.getLogger(__name__)

# Multilingual by default: all-MiniLM-L6-v2 is English-only, so non-English
# documents got near-random embeddings and therefore near-random clusters.
# e5-small over paraphrase-multilingual-MiniLM-L12-v2 for the context window:
# 512 tokens vs 128. At 128 every letterheaded PDF (university header, CNPJ,
# address) embedded to the same boilerplate and collapsed into one cluster.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
# Pinned: an upstream update can't silently change the clusters, and a pinned
# commit loads from the local cache with no network round trip.
EMBEDDING_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
# e5 wants a task prefix; its model card specifies "query: " for symmetric
# tasks like clustering.
EMBEDDING_PREFIX = "query: "

# Embeddings of documents already seen, so a re-run (or --into over a big
# archive) only encodes what changed. Vectors are derived from content, so
# the file is private to the user and rows unseen for a while are dropped.
CACHE_PATH = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "file-organizer", "embeddings.sqlite",
)
CACHE_MAX_AGE_DAYS = 90
# Folder for documents too far from every cluster centroid to belong anywhere.
MISC_FOLDER = "Misc"
# The smallest subfolder worth making: a folder of 2x this many files may
# be split (see _organize_clusters). With 4 or 5, the demo got 1-file
# subfolders; 6 is the smallest that kept it as it was.
MIN_SUBFOLDER = 6
# --llm-names: a local Ollama server. Loopback only, on purpose: a host
# option would be a way for the documents' keywords to leave the machine.
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
# How much of each document to read. The embedding model only sees ~512
# tokens (roughly 2000-2500 characters), so the rest of a long PDF was pure
# cost: on ~2000 files, reading everything took 181 s of a 411 s run.
READ_CHARS = 5000


# Languages --lang auto chooses among (YAKE ships stopwords for 34; these
# are the common ones, which keeps close pairs like pt/gl or no/da out).
AUTO_LANGS = ["en", "pt", "es", "fr", "de", "it", "nl"]

# Words of speech that YAKE's lists lack: transcribed screen recordings were
# named "Então_básicas_deles"; with these, "Vetor_algoritmos_implementados",
# and the demo and a real 185-file folder kept every name. Only for names:
# added to language detection too, they moved files between folders.
SPOKEN_STOPWORDS = {
    # pt
    "então", "entao", "deles", "delas", "dele", "dela", "gente", "né", "ne", "tipo", "tá", "ta", "aí",
    "daí", "beleza", "okay", "ok", "pra", "pro", "tô", "cara", "bom", "sim", "aqui", "vamos", "coisa",
    "coisas", "obrigado", "obrigada",
    # en
    "um", "uh", "yeah", "gonna", "wanna", "kinda", "like", "so", "right", "well", "actually",
    "basically", "thing", "things",
    # Only measured words: other languages' fillers, unmeasured, broke
    # "Buenos_aires" - YAKE drops a final s, so "Buenos" matched "bueno".
}

# Known-noise directory/file names that aren't already caught by the
# hidden-entry (dot-prefix) check - e.g. .git, .DS_Store are dotfiles already.
DEFAULT_SKIP_NAMES = {"__pycache__", "node_modules"}


def _stopword_sets(langs):
    """{lang: YAKE's bundled stopword set} for each language code.

    Reads the lists back off throwaway extractors rather than opening the
    bundled .txt files directly - their location moves between YAKE versions.
    An unknown language code falls back to YAKE's language-agnostic list.
    """
    return {lang: set(yake.KeywordExtractor(lan=lang).stopword_set) for lang in langs}


def _stopwords(langs):
    """Stopwords for naming folders: the union of YAKE's bundled lists (YAKE
    only takes one `lan`, so a pt+en directory always had the wrong
    stopwords for half its files) plus SPOKEN_STOPWORDS.
    """
    return set().union(*_stopword_sets(langs).values()) | SPOKEN_STOPWORDS


def _detect_languages(texts, stopword_sets):
    """Per text, the language whose stopwords it uses most (ties: first
    listed), or "" for a text with no stopwords at all - a bare filename, an
    image. Plain counting got all 88 test texts right (the 68 pt/en demo
    files plus 20 es/fr/de/it/nl Wikipedia excerpts) across AUTO_LANGS.
    """
    detected = []
    for text in texts:
        words = re.findall(r"\w+", text.lower())
        scores = {lang: sum(w in stopwords for w in words) for lang, stopwords in stopword_sets.items()}
        best = max(scores, key=scores.get)
        detected.append(best if scores[best] else "")
    return np.array(detected)


def _center_by_language(embeddings, languages):
    """Subtract each language's mean embedding, then re-normalize.

    Multilingual models still encode *which language* a text is in, strongly
    enough that same-language documents on different topics look closer than
    same-topic documents across languages - so a pt+en folder got split by
    language, not topic. Moving every language's centre to the origin removes
    that offset. On examples/demo's 64 topic texts (8 topics, pt+en):
    adjusted Rand vs. the true topics at k=8 went 0.34 -> 1.00.

    With fewer than two languages of 2+ documents each, the folder's mean
    is subtracted instead: e5's vectors share a large common part, so raw
    cosines crowd around 0.8 (YAKE candidates scored 0.81-0.83 against a
    folder of transcripts, which made the naming filter a coin toss), and
    clusters come out worse. Demo files of one language only, ARI vs the
    true topics: pt 0.667 -> 0.768 (Misc 7 -> 3), en 0.918 -> 1.000.
    ponytail: a language with a single document stays uncentred (its own
    mean would zero it), so it tends to land in Misc.
    """
    groups = [lang for lang in set(languages) if (languages == lang).sum() >= 2]
    if len(groups) < 2:
        if len(embeddings) < 2:
            return embeddings
        languages, groups = np.zeros(len(embeddings)), [0]
    centered = np.array(embeddings, dtype=float)
    for lang in groups:
        mask = languages == lang
        centered[mask] -= centered[mask].mean(axis=0)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.maximum(norms, 1e-12)


def _elbow_k(K, distortions):
    """k at the inertia curve's sharpest bend (max 2nd difference), or None.

    np.diff(d, 2)[i] is centred on d[i + 1], hence the +1. Needs at least 3
    points (i.e. at least 5 documents) to have a 2nd difference at all.
    """
    second_derivative = np.diff(distortions, 2)
    if len(second_derivative) == 0:
        return None
    return K[int(np.argmax(second_derivative)) + 1]


def _misc_labels(embeddings, labels, centers, z, min_files=2):
    """Relabel as -1 (the Misc folder) documents that don't belong anywhere.

    KMeans forces every document into some cluster, so a one-off gets glued
    to its nearest neighbours. A document goes to Misc if it is
    - unusually far from its own centroid (distance > mean + z std), or
    - closer, on average, to another cluster than to its own (negative
      silhouette), or
    - left in a cluster of fewer than min_files - a one-file folder helps
      nobody (--min-files raises the bar).
    Measured on the demo: 3 of the 4 one-offs caught (the old distance-only
    rule caught 2), same single false positive; on a real 32-file folder it
    also pulled out exactly the files sitting in the wrong group.
    ponytail: silhouette_samples is O(n^2); fine to a few thousand files.
    """
    labels = np.array(labels)
    dist = np.linalg.norm(embeddings - centers[labels], axis=1)
    misc = dist > dist.mean() + z * dist.std()
    if 1 < len(set(labels)) < len(labels):
        misc |= silhouette_samples(embeddings, labels) < 0
    labels[misc] = -1
    kept, counts = np.unique(labels[labels >= 0], return_counts=True)
    labels[np.isin(labels, kept[counts < min_files])] = -1
    return labels


# KMeans runs behind each consensus. Which runs they are still moves the
# result: over 5 sets of seeds, the Downloads below put 14-28 of its 185
# entries in Misc with 50 runs (28 with seeds 0-49), 13-22 with 100; the
# mix's ARI 0.34-0.43 and 0.36-0.43. 20 runs: stability 0.52, Misc 28.
CONSENSUS_RUNS = 100


def _consensus_labels(embeddings, k, runs=CONSENSUS_RUNS):
    """k cluster labels that many KMeans runs agree on: files go together
    as often as the runs (one seed each) put them together, by average
    linkage on how often each pair was apart.

    On a weakly structured folder (a real 185-entry Downloads, silhouette
    0.07) one KMeans run lands on one of many near-equal partitions: with
    5% of the entries left out (10 draws) its top level agreed with the
    full run's at adjusted Rand 0.36 (min 0.29) - 0.31-0.43 just changing
    the seed - though 9 of 10 draws picked the same k. With the consensus:
    0.59 (min 0.50). A 165-file mix of 18 projects: 0.35 -> 0.67, ARI
    against the project each file came from 0.27 -> 0.37; Misc 18 -> 22
    and 31 -> 19. The demo: ARI 0.90 -> 0.91, pt-only 0.77 -> 0.90,
    en-only 1.00, capped at 4 folders 0.79 -> 0.91; Kooha unchanged; run
    time 3.7 -> 4.1 s. Measured and dropped: picking k differently (the
    smallest within 0.005-0.01 of the best silhouette, or the most stable
    over subsamples) 0.39-0.40, and n_init 10 -> 50 0.41, each costing the
    demo up to 0.05. Cutting at "together in most runs" instead of at k:
    0.59, but Misc 18 -> 53 and the mix's ARI 0.22.
    ponytail: an n x n matrix, like _misc_labels' silhouette_samples.
    Measured 2026-12-19 on synthetic embeddings (this whole stage: k, the
    runs, Misc): 2,000 entries 0.36 GB peak and 31 s, 5,000 1.0 GB and
    54 s, 10,000 3.3 GB and 96 s - so ~12 GB at 20,000. Count with a uint8
    `labels[:, None] == labels` instead of float64 one-hot products if a
    folder that big ever shows up (entries are a folder's direct entries;
    a subfolder is one).
    """
    together = np.zeros((len(embeddings), len(embeddings)))
    for seed in range(runs):
        onehot = np.eye(k)[KMeans(n_clusters=k, random_state=seed, n_init=1).fit_predict(embeddings)]
        together += onehot @ onehot.T
    return AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(1 - together / runs)


def _keep_stems_together(folders):
    """Files sharing a name but not an extension (report.pdf, report.docx)
    are one document: all of them go to the folder holding most of them
    (on a tie, the first one that isn't Misc).
    ponytail: exact stems only; numbered series (lesson01, lesson02) aren't
    grouped - add when a real folder shows them split."""
    where = {file: folder for folder, files in folders.items() for file in files}
    groups = {}
    for file in where:
        stem, ext = os.path.splitext(file)
        if ext:
            groups.setdefault(stem.lower(), []).append(file)
    for files in groups.values():
        votes = Counter(where[file] for file in files)
        if len(votes) > 1:
            best = max(votes, key=lambda folder: (votes[folder], folder != MISC_FOLDER))
            for file in files:
                where[file] = best
    result = {}
    for file, folder in where.items():
        result.setdefault(folder, []).append(file)
    return {folder: result[folder] for folder in folders if folder in result}  # same order, none left empty


def _folder_name(keywords, taken=()):
    """Folder name from the top-2 keywords, minus words they share.

    YAKE's top keywords overlap constantly ("engenharia eletrica" +
    "energia eletrica"), which used to produce names like
    "Engenharia_eletrica_energia_eletrica". `taken` words (a parent
    folder's) are skipped too, and so are keywords made only of them, so a
    subfolder names what sets it apart from its parent; "" if nothing does.
    Words match regardless of accents: a file named "Circuitos_Eletricos"
    and its text "elétricos" gave "Circuitos_eletricos_elétricos".
    """
    seen, words = {_fold(w) for w in taken}, []
    keywords = [k for k in keywords if any(_fold(w) not in seen for w in k.split())]
    for keyword in keywords[:2]:
        for word in keyword.split():
            if _fold(word) not in seen:
                seen.add(_fold(word))
                words.append(word)
    return "_".join(words).capitalize()


def _fold(word):
    """Lowercase without accents, for comparing words."""
    return "".join(c for c in unicodedata.normalize("NFKD", word.lower()) if not unicodedata.combining(c))


def _is_noise_entry(name, skip_noise, exclude_patterns):
    if skip_noise and (name.startswith(".") or name in DEFAULT_SKIP_NAMES):
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in exclude_patterns)


def read_content(full_path, db=None):
    """A file's text for embedding, or None (not a readable type, or failed
    to read - such a file is still clustered by its name).

    With db (the cache), the text of PDFs, images, audio and video - the
    slow readers: pypdf, OCR, speech - is kept under a hash of the file's
    bytes, so an unchanged file isn't read again, even moved or renamed.
    Other formats read in milliseconds and aren't stored.
    A change to what the readers return needs a new version in _text_key.
    """
    ext = os.path.splitext(full_path)[1].lower()
    key = _text_key(full_path) if db is not None and (ext == ".pdf" or ext in IMAGE_FILES or ext in AUDIO_FILES) else None
    if key:
        try:
            row = db.execute("SELECT text FROM texts WHERE key = ?", (key,)).fetchone()
            if row:
                db.execute("UPDATE texts SET last_seen = ? WHERE key = ?", (time.time(), key))
                return row[0]
        except sqlite3.Error as e:
            logger.debug(f"Text cache unreadable, reading {full_path}: {e}")
    try:
        if ext in READABLE_FILES:
            text = read_file(full_path, max_chars=READ_CHARS)
        elif ext in AUDIO_FILES:
            text = read_audio_metadata(full_path)
        elif ext in IMAGE_FILES:
            text = ocr_image(full_path)
        else:
            return None
    except Exception as e:  # not cached: it may be a passing problem
        logger.warning(f"Failed to read {full_path}: {e}")
        return None
    if key:
        try:
            db.execute("INSERT OR REPLACE INTO texts VALUES (?, ?, ?)", (key, text, time.time()))
        except sqlite3.Error as e:
            logger.debug(f"Could not cache the text of {full_path}: {e}")
    return text


def _text_key(path):
    """The text cache's key: the file's sha256 plus what else changes the
    text read from it (installing tesseract makes scans readable). The
    last part is the readers' version: bump it when read_file's PDF or OCR
    output changes (2: accents joined; 3: OCR keeps confident words; 4: pypdf
    7.2.0, which changed 56 of 381 real PDFs: fewer false line breaks; 5:
    pypdf 7.4.2, 41 of 381), or the speech reader's (1).

    Audio and video hash their size and first and last MiB, not every
    byte: hashing runs at ~2 GB/s from the page cache (far slower from a
    cold disk), so a 2 GB video would cost more than transcribing its first
    minute. Those MiB hold the container's header and index. ponytail: two
    files alike in size, start and end but not in between would share a
    text; hash every byte if that ever happens.
    """
    try:
        with open(path, "rb") as f:
            if os.path.splitext(path)[1].lower() in AUDIO_FILES:
                size = os.fstat(f.fileno()).st_size
                digest = hashlib.sha256(str(size).encode() + f.read(2**20))
                f.seek(max(size - 2**20, 0))
                digest.update(f.read())
                return (f"{digest.hexdigest()}:{utils.WHISPER_REVISION}:{utils.TRANSCRIBE_SECONDS}:"
                        f"{utils.speech_language}:{utils.AUDIO_AVAILABLE}:1")
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None
    return f"{digest}:{READ_CHARS}:{bool(TESSERACT)}:5"


def _close_text_cache(db):
    """Commit the texts read this run and drop those unseen for
    CACHE_MAX_AGE_DAYS."""
    if db is None:
        return
    try:
        with db:
            db.execute("DELETE FROM texts WHERE last_seen < ?", (time.time() - CACHE_MAX_AGE_DAYS * 86400,))
    except sqlite3.Error as e:
        logger.warning(f"Could not update the text cache: {e}")
    finally:
        db.close()


def _cache_key(text):
    # The model revision is part of the key, so a new model never reuses
    # vectors from the old one.
    return hashlib.sha256(f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}\n{text}".encode()).hexdigest()


def _open_cache():
    """The embedding cache, or None if it can't be opened - a cache problem
    must never fail a run."""
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        db = sqlite3.connect(CACHE_PATH)
        os.chmod(CACHE_PATH, 0o600)  # vectors and PDF/image text come from document content
        db.execute("CREATE TABLE IF NOT EXISTS docs (key TEXT PRIMARY KEY, vec BLOB, last_seen REAL)")
        db.execute("CREATE TABLE IF NOT EXISTS texts (key TEXT PRIMARY KEY, text TEXT, last_seen REAL)")
        return db
    except (sqlite3.Error, OSError) as e:
        logger.warning(f"Embedding cache unavailable ({CACHE_PATH}): {e}")
        return None


def _assign_to_folders(embeddings, archive_embeddings, archive_folders, z):
    """For --into: per document, the existing folder it fits (or None), and
    each folder's prototype (the mean of its files' embeddings).

    A document fits its nearest prototype if it is no farther from it than
    the archive's own files usually are from theirs: mean + z std over all
    of them, the same rule (and knob) as Misc. z = 0 always takes the
    nearest folder, as it disables Misc.

    "Their" prototype leaves each archive file out: n/(n-1) times its
    distance to the mean of all n, which is exactly its distance to the
    mean of the others. Measured with the file in, a 3-file folder's spread
    came out at 2/3 and almost nothing fit: of the demo's files filed by
    topic, with 1-2 per topic held out, 0/32 and 5/64 went back with 2-3
    files a folder in one language, 8/32 and 12/64 with 6-7 a folder in
    both. Left out: 32/32, 62/64, 30/32, 64/64, and no one-off joined a
    folder in the bilingual demo. ponytail: in one language with 2-3 files a
    folder, the demo's 2 one-offs did join one (their distance is within
    the topical files' range); the ratio of the nearest to the second
    nearest prototype tells them apart (one-offs 0.94-1.00, topical median
    0.82-0.89) - add it once more than 2-4 one-offs back it.
    """
    names = sorted(set(archive_folders))
    folder_of = np.array(archive_folders)
    protos = np.array([archive_embeddings[folder_of == name].mean(axis=0) for name in names])
    size = np.array([(folder_of == f).sum() for f in archive_folders])
    own = np.linalg.norm(archive_embeddings - protos[[names.index(f) for f in archive_folders]], axis=1)
    own = (own * size / np.maximum(size - 1, 1))[size > 1]  # a 1-file folder has no spread
    # Squared distances via dot products: an n x folders x dim array would
    # be hundreds of MB on a big folder.
    sq = (embeddings ** 2).sum(axis=1)[:, None] - 2 * embeddings @ protos.T + (protos ** 2).sum(axis=1)[None, :]
    nearest = sq.argmin(axis=1)
    dist = np.sqrt(np.maximum(sq[np.arange(len(embeddings)), nearest], 0))
    if not z:
        fits = np.ones(len(embeddings), dtype=bool)
    else:  # only 1-file folders: no spread to compare with, so nothing fits
        fits = dist <= own.mean() + z * own.std() if own.size else np.zeros(len(embeddings), dtype=bool)
    return [names[j] if ok else None for j, ok in zip(nearest, fits)], dict(zip(names, protos))


def _file_scores(paths, embeddings, folders, centroids=None):
    """{file: cosine similarity to its folder's centroid}, rounded - a low
    score is a placement worth checking. `centroids` overrides the mean of
    a folder's files from this run (for --into, the archive's prototype)."""
    index = {path: i for i, path in enumerate(paths)}
    scores = {}
    for folder, files in folders.items():
        rows = np.asarray(embeddings[[index[f] for f in files]], dtype=float)
        centre = (centroids or {}).get(folder)
        centre = rows.mean(axis=0) if centre is None else np.asarray(centre, dtype=float)
        centre = centre / max(np.linalg.norm(centre), 1e-12)
        sims = rows @ centre / np.maximum(np.linalg.norm(rows, axis=1), 1e-12)
        scores.update(zip(files, np.round(sims, 2).tolist()))
    return scores


def _llm_folder_name(model, keywords, files):
    """A short folder name from a local Ollama model, or None on any failure
    (the caller keeps YAKE's name). One call per cluster, not per file."""
    # Without the examples and the explicit don'ts, a 1.5B model answered
    # "StockExch", "WorldCup2022" (a made-up year), "Bachmusique".
    prompt = (
        "You name folders for a document organizer. Below are the keywords and some file names "
        "of one folder. Reply with a plain folder name of 1 to 3 common words for their shared "
        'topic, like "Astronomy", "Brazilian food" or "Football rules": no abbreviations, '
        "no dates or numbers, no file names, in the language of the keywords. "
        "Reply with the name only.\n"
        f"Keywords: {', '.join(keywords)}\n"
        f"File names: {', '.join(files)}"
    )
    request = urllib.request.Request(
        # temperature 0 + seed: the same folder gets the same name every run
        # (Ollama's default 0.8 renamed half the demo's folders between runs).
        OLLAMA_URL, data=json.dumps({"model": model, "prompt": prompt, "stream": False,
                                     "options": {"temperature": 0, "seed": 0}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        # No proxies: urllib would otherwise honour http_proxy even for
        # 127.0.0.1 and hand the keywords to whatever proxy is configured.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=120) as response:
            reply = json.load(response).get("response", "")
    except (OSError, ValueError) as e:
        logger.warning(f"Local LLM naming failed ({e}); keeping the keyword name")
        return None
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    # Hyphens and underscores separate words too, so the 3-word cap holds.
    words = re.sub(r"[\W_]+", " ", reply.splitlines()[0] if reply else "").split()
    name = "_".join(words[:3])[:40].strip("_-")
    # The supported languages are all Latin-script; Qwen drifted into
    # Chinese mid-name ("Classical音乐") - keep YAKE's name instead.
    if any(ord(c) > 0x24F for c in name):
        return None
    return name[:1].upper() + name[1:] or None


def _load_model():
    """The embedding model, from the local cache without touching the network.

    Without local_files_only, huggingface_hub sends a request to
    huggingface.co on every load just to check for updates, even with the
    model cached. Only the very first run (nothing cached yet) downloads.
    """
    try:
        return Embedder(EMBEDDING_MODEL, EMBEDDING_REVISION, local_files_only=True)
    except OSError:
        logger.info(f"Downloading the embedding model once (~470 MB) from huggingface.co: {EMBEDDING_MODEL}")
        return Embedder(EMBEDDING_MODEL, EMBEDDING_REVISION)


class DocumentAnalyzer:
    """Groups the documents of a directory by content: embeddings, KMeans,
    YAKE folder names. analyze_directory proposes the folders;
    organize.organize_files moves the files."""

    def __init__(self, path_weight=2, max_clusters=10, yake_ngram=2, yake_top=5, skip_noise=True, exclude_patterns=None, lang="auto", misc_threshold=2.0, use_cache=True, depth=3, llm_names=None, min_files=2, spaced_names=False):
        if max_clusters < 3:
            raise ValueError("max_clusters must be at least 3 (k=2 needs to be a testable candidate)")
        self._model = None  # loaded on first use: a fully cached run never needs it
        # lang picks the stopword lists - with the wrong one, the target
        # language's stopwords ("de", "do", "para", ...) become folder names -
        # and the languages each document is detected among, so embeddings
        # can be centred per language (see _center_by_language).
        # "auto" detects among AUTO_LANGS; a comma-separated list ("pt,en")
        # restricts detection to those.
        self.auto_lang = lang.strip().lower() == "auto"
        langs = AUTO_LANGS if self.auto_lang else [p.strip() for p in lang.split(",") if p.strip()] or ["en"]
        self.stopword_sets = _stopword_sets(langs)
        self.yake_ngram, self.yake_top = yake_ngram, yake_top
        # Under auto, rebuilt in analyze_directory once the languages are known.
        self.kw_extractor = self._keyword_extractor(["en"] if self.auto_lang else langs)
        # Speech is in the one language named, or else detected per file.
        utils.speech_language = langs[0] if not self.auto_lang and len(langs) == 1 else None
        self.path_weight = path_weight
        self.max_clusters = max_clusters
        self.skip_noise = skip_noise
        self.exclude_patterns = exclude_patterns or []
        self.misc_threshold = misc_threshold
        self.use_cache = use_cache
        self.depth = depth
        self.llm_names = llm_names
        self.min_files = min_files
        self.spaced_names = spaced_names  # "Solar system" instead of "Solar_system"
        # Filled by analyze_directory / _find_optimal_clusters, for --report.
        self.last_run = None
        self.k_scores = None
        self._text_db = None  # the cache, open only while analyze_directory reads files

    @property
    def model(self):
        if self._model is None:
            self._model = _load_model()
        return self._model

    def analyze_directory(self, path, into=None, folders=None):
        """
        Analyzes all files in the specified directory and organizes them into clusters.

        Args:
            path (str): Path to the directory to analyze
            into (str): Optional folder of already-organized subfolders. A
                document that fits one of them is filed there; the rest are
                clustered into new folders as usual.
            folders (int or list): An int makes exactly that many folders (top
                level; with `into`, new folders) instead of picking the
                number, with no Misc - two that get the same name still merge.
                A list of names groups the documents (with `into`, the ones
                that fit no existing folder) into that many folders and gives
                each the name nearest it.

        Returns:
            dict: {folder name: [file names in path]}; with depth > 1 a
            folder name can be "Parent/Child" (see _organize_clusters).

        Raises:
            ValueError: If the path is invalid or directory is empty
            FileNotFoundError: If the specified path does not exist
            PermissionError: If access to the directory is denied
            RuntimeError: If clustering fails due to insufficient data
        """
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Invalid directory path provided")
        n_folders, names = (folders, None) if isinstance(folders, int) else (None, folders or None)
        if n_folders is not None and n_folders < 1:
            raise ValueError("The number of folders must be at least 1")

        for folder in (path, into) if into else (path,):
            if not os.path.exists(folder):
                raise FileNotFoundError(f"Directory not found: {folder}")
            if not os.path.isdir(folder):
                raise ValueError(f"Path is not a directory: {folder}")
            if not os.access(folder, os.R_OK):
                raise PermissionError(f"Permission denied for directory: {folder}")

        # Per-stage timings go to the INFO log, to see where time goes on
        # big folders.
        started = time.perf_counter()
        self._text_db = _open_cache() if self.use_cache else None
        try:
            archive = self._scan_archive(into) if into else []
            # The --into folders are destinations, not documents: never
            # cluster them (or `into` itself, if it sits inside `path`).
            destinations = {os.path.realpath(os.path.join(into, folder)) for folder, _ in archive} | {os.path.realpath(into)} if into else set()
            files_data = self._scan_directory(path, destinations)
        finally:
            _close_text_cache(self._text_db)
            self._text_db = None

        if not files_data:
            raise ValueError("No valid files found in directory")

        # Object arrays, so boolean masks pick files (np.array would pad every text to the longest).
        paths = np.array([d["Path"] for d in files_data], dtype=object)
        contents = [d["Content"] for d in files_data]
        texts = np.array([create_weighted_text(p, c, path_weight=self.path_weight)
                          for p, c in zip(paths, contents)], dtype=object)

        no_text = sum(1 for d in files_data if d["Path"].lower().endswith(".pdf") and d["Content"] == "")
        if no_text:
            logger.info(f"{no_text} PDF(s) have no text layer (scans?), so only their names count"
                        + ("" if TESSERACT else " - install tesseract to OCR them"))

        # Generate embeddings for clustering. Archive files (--into) are
        # embedded and language-centred together with the new ones, so
        # both live in the same space.
        all_texts = texts.tolist() + [text for _, text in archive]
        logger.info(f"Read {len(all_texts)} entries in {time.perf_counter() - started:.1f}s; generating embeddings...")
        started = time.perf_counter()
        embeddings = self._embed(all_texts)

        languages = _detect_languages(all_texts, self.stopword_sets)
        counts = Counter(lang or "none" for lang in languages.tolist())
        logger.info(f"Detected languages: {dict(counts)}")
        raw = embeddings[:len(paths)]  # folder names (a list in `folders`) are matched against these
        embeddings = _center_by_language(embeddings, languages)
        if self.auto_lang:
            found = [lang for lang in self.stopword_sets if lang in set(languages)]
            self.kw_extractor = self._keyword_extractor(found or ["en"])
        embeddings, archive_embeddings = embeddings[:len(paths)], embeddings[len(paths):]
        logger.info(f"Embedded in {time.perf_counter() - started:.1f}s; determining the number of clusters...")

        folders, centroids = {}, {}
        fits = [None] * len(paths)
        if archive:
            fits, centroids = _assign_to_folders(embeddings, archive_embeddings, [f for f, _ in archive], self.misc_threshold)
            for file, folder in zip(paths, fits):
                if folder:
                    folders.setdefault(folder, []).append(file)
            logger.info(f"{sum(map(bool, fits))} of {len(paths)} entries fit an existing folder in {into}")
        elif into:
            logger.warning(f"{into} has no subfolders with files; clustering everything into new folders")

        rest = np.array([folder is None for folder in fits])
        self.k_scores = None
        if rest.any() and names:
            # Exactly len(names) clusters, each named by the name nearest its
            # (uncentred: a bare name has no language group to be centred
            # with) centre, one name per cluster. On the demo's 8 topics:
            # ARI 0.89 with Portuguese names and with English ones. Sending
            # each document to its nearest name instead: 1.00 in English but
            # 0.75 in Portuguese - uncentred vectors still carry the language.
            labels = self._cluster(embeddings[rest], len(names))
            groups = np.unique(labels)
            centres = np.array([raw[rest][labels == group].mean(axis=0) for group in groups])
            rows, cols = linear_sum_assignment(-(centres @ self._embed(names).T))
            files = paths[rest]
            for row, col in zip(rows, cols):
                folders.setdefault(names[col], []).extend(files[labels == groups[row]].tolist())
        elif rest.any():
            # A couple of strays don't deserve a new folder next to the user's own.
            labels = np.full(rest.sum(), -1) if archive and rest.sum() < 3 else self._cluster(embeddings[rest], n_folders)
            k_scores = self.k_scores  # sub-clustering (depth > 1) overwrites it
            started = time.perf_counter()
            # Subfolders only under a picked k: --folders N means N folders.
            silhouette = max(k_scores["silhouette"]) if k_scores and not n_folders else None
            new = self._organize_clusters(paths[rest], texts[rest], labels, embeddings[rest], self.depth,
                                          silhouette=silhouette)
            for folder, files in new.items():
                # Only folders named here: --into's are the user's own.
                folders.setdefault(folder.replace("_", " ") if self.spaced_names else folder, []).extend(files)
            self.k_scores = k_scores
            logger.info(f"Named folders in {time.perf_counter() - started:.1f}s")
        folders = _keep_stems_together(folders)

        sensitive = {}
        for file, content in zip(paths, contents):
            kinds = sensitive_kinds(content) if content else set()
            if kinds:
                sensitive[file] = sorted(kinds)
        if sensitive:
            logger.warning(f"{len(sensitive)} file(s) contain a CPF or card number")

        self.last_run = {
            "paths": paths.tolist(),
            "texts": texts.tolist(),  # for split_folder's names
            "contents": contents,  # the app's preview, so nothing is read twice
            "embeddings": embeddings,
            "k_scores": self.k_scores,
            "scores": _file_scores(paths.tolist(), embeddings, folders, centroids),
            "sensitive": sensitive,
        }
        return folders

    def _scan_directory(self, path, destinations):
        """[{"Path": name, "Content": text or None}] per top-level entry of
        path; a subfolder is one entry (see _analyze_folder). Skips noise,
        symlinked folders, `destinations` and folders a previous run created."""
        files_data = []
        with os.scandir(path) as dir_iter:
            for entry in dir_iter:
                if _is_noise_entry(entry.name, self.skip_noise, self.exclude_patterns):
                    continue
                try:
                    if entry.is_file():
                        file_data = {"Path": entry.name, "Content": read_content(entry.path, self._text_db)}
                    else:
                        if entry.is_symlink():
                            logger.info(f"Skipping symlinked directory: {entry.name}")
                            continue
                        if os.path.realpath(entry.path) in destinations:
                            continue
                        if os.path.exists(os.path.join(entry.path, ORGANIZED_MARKER)):
                            logger.info(f"Skipping previously organized folder: {entry.name}")
                            continue
                        file_data = self._analyze_folder(entry)
                    files_data.append(file_data)
                    if len(files_data) % 100 == 0:  # progress for the app on big folders
                        logger.info(f"Read {len(files_data)} entries...")
                except Exception as e:
                    logger.error(f"Error processing entry {entry.name}: {str(e)}")
        return files_data

    def _scan_archive(self, into):
        """[(folder, text)] for every file under each top-level subfolder of
        `into` - the folders --into can file new documents into.
        ponytail: reads every archive file on each run (the cache saves the
        encoding, and the reading only for PDFs and images); nested folders
        aren't targets of their own.
        """
        with os.scandir(into) as entries:
            folders = [e for e in entries if e.is_dir(follow_symlinks=False)
                       and not _is_noise_entry(e.name, self.skip_noise, self.exclude_patterns)]
        docs = []
        for folder in folders:
            for root, dirs, files in os.walk(folder.path):
                dirs[:] = [d for d in dirs if not _is_noise_entry(d, self.skip_noise, self.exclude_patterns)]
                for name in files:
                    if name == ORGANIZED_MARKER or _is_noise_entry(name, self.skip_noise, self.exclude_patterns):
                        continue
                    content = read_content(os.path.join(root, name), self._text_db)
                    docs.append((folder.name, create_weighted_text(name, content, path_weight=self.path_weight)))
        return docs

    def _embed(self, texts):
        """Normalized embeddings of texts, encoding only those not in the cache.

        Unit length (Embedder.encode always normalizes) makes KMeans'
        Euclidean distance monotonic in cosine distance, which is the metric
        these embeddings are trained for.
        """
        texts = [EMBEDDING_PREFIX + text for text in texts]
        keys = [_cache_key(text) for text in texts]
        db = _open_cache() if self.use_cache else None
        vectors = {}
        if db:
            try:
                for key in keys:  # ponytail: one query per key; trivial next to encoding
                    row = db.execute("SELECT vec FROM docs WHERE key = ?", (key,)).fetchone()
                    if row:
                        vectors[key] = np.frombuffer(row[0], dtype=np.float32)
            except sqlite3.Error as e:
                logger.warning(f"Embedding cache unreadable, ignoring it: {e}")
                vectors = {}

        missing = [i for i, key in enumerate(keys) if key not in vectors]
        if vectors:
            logger.info(f"{len(texts) - len(missing)} of {len(texts)} embeddings from the cache")
        if missing:
            try:
                encoded = self.model.encode([texts[i] for i in missing])
            except Exception as e:
                raise RuntimeError(f"Failed to generate embeddings: {e}") from e
            for i, vector in zip(missing, encoded):
                vectors[keys[i]] = np.asarray(vector, dtype=np.float32)

        if db:
            try:
                now = time.time()
                with db:
                    db.executemany("INSERT OR REPLACE INTO docs VALUES (?, ?, ?)",
                                   [(key, vectors[key].tobytes(), now) for key in set(keys)])
                    db.execute("DELETE FROM docs WHERE last_seen < ?", (now - CACHE_MAX_AGE_DAYS * 86400,))
            except sqlite3.Error as e:
                logger.warning(f"Could not update the embedding cache: {e}")
            finally:
                db.close()
        return np.array([vectors[key] for key in keys])

    def _cluster(self, embeddings, k=None, max_k=None, min_files=None):
        """Cluster labels for the embeddings: pick k (up to max_k, by default
        max_clusters), take the partition many KMeans runs agree on, then send the documents that don't belong
        anywhere - or sit in a cluster of fewer than min_files (by default
        --min-files) - to Misc (label -1). A given k (--folders N) means
        exactly k folders, so no Misc then."""
        fixed = bool(k)
        if fixed:
            k = min(k, len(embeddings))  # never more folders than documents
        else:
            started = time.perf_counter()
            try:
                k = self._find_optimal_clusters(embeddings, max_k=max_k or self.max_clusters)
            except Exception as e:
                raise RuntimeError(f"Failed to find optimal clusters: {e}") from e
            logger.info(f"Picked k={k} in {time.perf_counter() - started:.1f}s")

        try:
            if fixed or k < 2:
                labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(embeddings)
            else:  # a picked k: the partition most runs agree on
                labels = _consensus_labels(embeddings, k)
        except Exception as e:
            raise RuntimeError(f"Clustering failed: {e}") from e

        if self.misc_threshold and not fixed:
            centers = np.array([embeddings[labels == c].mean(axis=0) for c in range(k)])
            labels = _misc_labels(embeddings, labels, centers, self.misc_threshold, min_files or self.min_files)
        return labels

    def split_folder(self, name, files):
        """({folder: [files]}, {file: score}) splitting one folder of the last
        run (the UI's Split) into "name/Child" subfolders; files that fit
        none stay in `name`, as with --depth."""
        if len(files) < 4:
            raise ValueError("A folder needs at least 4 files to be split")
        index = {path: i for i, path in enumerate(self.last_run["paths"])}
        rows = [index[file] for file in files]
        embeddings = self.last_run["embeddings"][rows]
        texts = [self.last_run["texts"][i] for i in rows]
        split = self._organize_clusters(files, texts, self._cluster(embeddings), embeddings, 1, name)
        if self.spaced_names:  # the children only: `name` is whatever the user typed
            split = {name + folder[len(name):].replace("_", " "): members for folder, members in split.items()}
        return split, _file_scores(files, embeddings, split)

    def _analyze_folder(self, folder_path):
        """A subfolder as one document: its files' names and text, recursively."""
        file_data = {
            "Path": os.path.basename(folder_path),
            "Content": ""
        }

        for entry in os.scandir(folder_path):
            if _is_noise_entry(entry.name, self.skip_noise, self.exclude_patterns):
                continue

            # entry.path is already the full path - os.path.join(folder_path, entry)
            # would double it, since DirEntry.__fspath__ returns entry.path too.
            full_path = entry.path

            if entry.is_file():
                # Once the folder has enough text for the embedding, the rest
                # of its files only contribute their names.
                full = len(file_data["Content"]) >= READ_CHARS
                file_data["Content"] += entry.name + ((None if full else read_content(full_path, self._text_db)) or "")

            else:
                if entry.is_symlink():
                    logger.warning(f"Skipping symlinked directory: {full_path}")
                    continue
                # Recursively process subfolders
                subfolder_data = self._analyze_folder(full_path)
                file_data["Content"] += subfolder_data["Content"]

        return file_data

    def _find_optimal_clusters(self, embeddings, max_k=10):
        self.k_scores = None
        # Fewer than 3 documents can't be meaningfully split into 2+ clusters.
        if len(embeddings) <= 2:
            return 1

        distortions = []
        silhouette_scores = []
        davies_bouldin_scores = []
        # Up to max_k inclusive, capped at len(embeddings) - 1: silhouette_score
        # needs fewer clusters than samples (k == n would crash mid-loop).
        K = range(2, min(max_k, len(embeddings) - 1) + 1)

        # Calculate multiple metrics
        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(embeddings)

            distortions.append(kmeans.inertia_)
            # silhouette is O(n^2): estimate it from a sample on big folders.
            silhouette_scores.append(silhouette_score(
                embeddings, kmeans.labels_, random_state=0,
                sample_size=2000 if len(embeddings) > 2000 else None,
            ))
            davies_bouldin_scores.append(davies_bouldin_score(embeddings, kmeans.labels_))

        # Each metric's best k is kept for --report, but silhouette alone
        # decides. It used to be the median of the three, which lets two low
        # votes win: on 134 real PDFs elbow voted 3 and Davies-Bouldin 2
        # against silhouette's 10, so they became 3 folders, one of 61
        # unrelated files; silhouette's 10 were coherent. Same k as the
        # median on the demo (10, adjusted Rand 0.90) and on 1,971 license
        # texts (all three voted 3). Median of elbow and silhouette only: 6
        # on the PDFs, demo ARI 0.79. (Calinski-Harabasz, before
        # Davies-Bouldin, voted 2 on nearly every real folder.) The elbow
        # vote is None below 5 documents (no 2nd difference yet).
        # Silhouette was still rising at 10 on the PDFs (and on a 184-file
        # Downloads): max_k caps it, and at 20 it took 20 (too fragmented: 21
        # files in Misc, a flat list too long to scan). The subfolders of
        # _organize_clusters take what the cap leaves mixed.
        votes = {
            "silhouette": K[int(np.argmax(silhouette_scores))],
            "davies_bouldin": K[int(np.argmin(davies_bouldin_scores))],
            "elbow": _elbow_k(K, distortions),
        }
        k_optimal = votes["silhouette"]  # in K, so already 2 <= k < n

        self.k_scores = {
            "k": list(K),
            "inertia": distortions,
            "silhouette": silhouette_scores,
            "davies_bouldin": davies_bouldin_scores,
            "votes": votes,
            "chosen": k_optimal,
        }
        return k_optimal

    def _organize_clusters(self, paths, texts, labels, embeddings=None, depth=1, parent="", silhouette=None):
        """{folder: [files]} from each file's cluster label (-1 = Misc).

        With depth > 1, a cluster becomes "Parent/Child" folders when its own
        split is as clear as the one that made it: the best silhouette inside
        it (k up to one per MIN_SUBFOLDER files) at least `silhouette`, the
        level above's, and 2+ subfolders left after Misc. A file the lower
        level sends to Misc stays in the parent folder itself, and so does a
        subfolder of fewer than MIN_SUBFOLDER files, or one with no words of
        its own: the parent was named after it (on a real Downloads that gave
        "Delf_dalf_ttp/Cluster_0" for the DELF forms). On the demo
        (8 topics) no folder splits; with the top level capped at 4 folders,
        agreement of the final folders with the topics went from 0.39 to
        0.78, at 3 from 0.30 to 0.69; on a real 185-file Downloads, 3 of 11
        folders split in two (contracts vs a police report, exams vs
        lectures), in the same run time.
        """
        folder_structure = {}
        taken = set(re.split(r"[_/\s]+", parent.lower())) if parent else set()  # \s: names typed in the UI
        paths, texts, labels = np.asarray(paths, dtype=object), np.asarray(texts, dtype=object), np.asarray(labels)

        # A top-level cluster far less coherent than the others (mean cosine
        # to its centre below mean - std over the clusters, the app's
        # "doubtful" cut) is a mix, not a topic: if it splits, its subfolders
        # go to the top level and its leftovers to Misc, instead of sitting
        # under a name that fits none of them. Measured 2026-12-19: on a real
        # 185-entry Downloads only "Define_acer" (0.35, cut 0.40; its parts
        # far apart on the map), the good parents at 0.44-0.47; on the demo
        # capped at 4 folders only the economics + machine learning mix
        # (0.27, cut 0.33).
        coherence, weak = {}, float("-inf")
        if not parent and depth > 1 and embeddings is not None:
            clusters = {c: paths[labels == c].tolist() for c in set(labels.tolist()) - {-1}}
            scores = _file_scores(paths.tolist(), embeddings, clusters)
            coherence = {c: fmean(scores[f] for f in files) for c, files in clusters.items()}
            if len(coherence) >= 3:
                weak = fmean(coherence.values()) - pstdev(coherence.values())

        for cluster in dict.fromkeys(labels.tolist()):  # in order of first appearance
            mask = labels == cluster
            cluster_embeddings = None if embeddings is None else embeddings[mask]
            if cluster == -1:
                # Outliers have nothing in common to extract keywords from.
                name = parent or MISC_FOLDER
            else:
                name = self._cluster_name(paths[mask].tolist(), texts[mask].tolist(), cluster_embeddings, taken)
                name = (f"{parent}/{name}" if name else parent) if parent else name or f"Cluster_{cluster}"
                if depth > 1 and silhouette is not None and mask.sum() >= 2 * MIN_SUBFOLDER:
                    self.k_scores = None
                    sub_labels = self._cluster(cluster_embeddings, max_k=min(self.max_clusters, mask.sum() // MIN_SUBFOLDER),
                                               min_files=MIN_SUBFOLDER)
                    clearer = self.k_scores and max(self.k_scores["silhouette"]) >= silhouette
                    if clearer and len(set(sub_labels.tolist()) - {-1}) >= 2:
                        sub = self._organize_clusters(paths[mask], texts[mask], sub_labels, cluster_embeddings, depth - 1,
                                                      "" if coherence.get(cluster, 1.0) < weak else name,
                                                      max(self.k_scores["silhouette"]))
                        for folder, files in sub.items():
                            folder_structure.setdefault(folder, []).extend(files)
                        continue
            # Different clusters can extract the same top keywords; merge into
            # the existing folder instead of overwriting it and losing files.
            folder_structure.setdefault(name, []).extend(paths[mask].tolist())

        return folder_structure

    def _cluster_name(self, files, texts, embeddings, taken):
        """YAKE's name for a cluster, or a local LLM's (--llm-names) given
        YAKE's keywords and the files nearest the cluster's centre."""
        keywords = self._extract_keywords(texts)
        if embeddings is not None and len(keywords) > 2:  # with 2 or fewer, nothing to drop
            # YAKE's candidates by closeness to the cluster's centre: a name
            # (an author's, a signature's) carries no topic and sinks.
            # ponytail: new keywords load the model even when every document
            # was cached (1-2 s, e.g. --into from cron).
            similarity = self._embed(keywords) @ embeddings.mean(axis=0)
            keywords = [k for k, s in zip(keywords, similarity) if s >= similarity.mean()]
        # No fallback to the unfiltered name: on 2,000 license texts that
        # produced "Public_license_general/Public_license_general".
        name = _folder_name(keywords, taken)
        if self.llm_names and keywords:
            if embeddings is not None:
                order = np.argsort(-(embeddings @ embeddings.mean(axis=0)))
                files = [files[i] for i in order]
            name = _llm_folder_name(self.llm_names, keywords, files[:5]) or name
        return name

    def _keyword_extractor(self, langs):
        return yake.KeywordExtractor(
            lan=langs[0], n=self.yake_ngram, top=self.yake_top, stopwords=_stopwords(langs)
        )

    def _extract_keywords(self, text_list):
        full_text = " ".join(text_list)
        keywords = self.kw_extractor.extract_keywords(full_text)
        return [kw[0] for kw in keywords]
