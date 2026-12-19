from pypdf import PdfReader
from pypdf.errors import PdfReadError
import csv
import fnmatch
import functools
import html.parser
import io
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unicodedata
import chardet
import numpy as np
import zipfile
import xml.etree.ElementTree as ET

try:
    import av  # the [audio] extra: decodes audio and video with ffmpeg's libraries, bundled
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False

logger = logging.getLogger(__name__)
# pypdf warns about every recoverable quirk in a PDF ("Ignoring wrong pointing
# object ..."), dozens per real-world file; only real failures matter here.
logging.getLogger("pypdf").setLevel(logging.ERROR)

# OCR for scanned PDFs and images, through the tesseract binary (like ffmpeg
# for audio: no Python dependency, and everything degrades to None without it).
TESSERACT = shutil.which("tesseract")
TESSERACT_LANGS = {"en": "eng", "pt": "por", "es": "spa", "fr": "fra", "de": "deu", "it": "ita", "nl": "nld"}
# Less than this from an image is noise (a photo, a logo), not a document.
OCR_MIN_CHARS = 20
# Words tesseract is less sure of than this are dropped, and an image where
# they are the majority is noise. On a real Downloads, a camera photo and a
# scanned handwritten page had a median word confidence of 35-40 (0-20% of
# words at 60+), and their junk ("ne i a a dd dá yO FF") put the photo in
# a folder of personal documents; screenshots, receipts, IDs and
# certificates had 91-96 (72-100%). Anything from 50 to 85 tells them apart.
OCR_MIN_CONF = 60


@functools.lru_cache(maxsize=None)
def _ocr_langs():
    """'eng+por'-style list of the installed Tesseract languages among
    TESSERACT_LANGS (the ones --lang auto detects)."""
    listing = subprocess.run([TESSERACT, "--list-langs"], capture_output=True, text=True).stdout
    installed = set(listing.split())
    return "+".join(code for code in TESSERACT_LANGS.values() if code in installed) or "eng"


def ocr_image(path):
    """Text tesseract reads in an image, one line per line, keeping the
    words it is OCR_MIN_CONF sure of; None without tesseract, when those are
    under half the words (a photo), or with too little text for a document."""
    if not TESSERACT:
        return None
    result = subprocess.run([TESSERACT, path, "stdout", "-l", _ocr_langs(), "tsv"],
                            capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    words = [row for row in csv.DictReader(io.StringIO(result.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
             if row.get("level") == "5" and (row.get("text") or "").strip()]
    sure = [row for row in words if float(row["conf"]) >= OCR_MIN_CONF]
    if len(sure) * 2 < len(words):
        return None
    lines = {}
    for row in sure:
        lines.setdefault((row["page_num"], row["block_num"], row["par_num"], row["line_num"]), []).append(row["text"].strip())
    text = "\n".join(" ".join(line) for line in lines.values())
    return text if len(text) >= OCR_MIN_CHARS else None


# PDFs typeset with LaTeX's old fonts extract accents as separate spacing
# marks before the letter: "El´etrica", "Fun¸c˜ao", "Dom´ınio" (dotless i).
# Those became folder names like "Circuitos_el´etricos".
SPACING_ACCENTS = {"´": "́", "ˆ": "̂", "˜": "̃", "¨": "̈", "¸": "̧"}
_SPACING_ACCENT = re.compile(f"([{''.join(SPACING_ACCENTS)}])([^\\W\\d_])")


def _join_spacing_accents(text):
    """"´e" -> "é", "¸c" -> "ç". Only when the pair composes into one
    character, so a stray mark elsewhere ("don´t") stays as it was.
    ponytail: the ASCII ` ^ ~ are left alone - they mean other things in
    ordinary text."""
    def join(m):
        letter = "i" if m[2] == "ı" else m[2]  # ı + acute is í
        joined = unicodedata.normalize("NFC", letter + SPACING_ACCENTS[m[1]])
        return joined if len(joined) == 1 else m[0]
    return _SPACING_ACCENT.sub(join, text)


def _ocr_pdf(reader, max_chars=None):
    """OCR of a PDF's page images, page by page until max_chars - for scans,
    which have no text layer. "" on any failure (e.g. an image format pypdf
    needs Pillow to decode): the file is then clustered by its name."""
    if not TESSERACT:
        return ""
    text = ""
    try:
        for page in reader.pages:
            for image in page.images:
                fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(image.name)[1] or ".png")
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(image.data)
                    text += (ocr_image(tmp) or "") + "\n"
                finally:
                    os.remove(tmp)
            if max_chars and len(text) >= max_chars:
                break
    except Exception as e:
        logger.debug(f"OCR of PDF page images failed: {e}")
    return text.strip()


_CPF = re.compile(r"(?<!\d)(\d{3})\.?(\d{3})\.?(\d{3})-?(\d{2})(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def _cpf_valid(digits):
    if len(set(digits)) == 1:  # 000.000.000-00 etc. pass the checksum
        return False
    for n in (9, 10):
        total = sum(int(d) * weight for d, weight in zip(digits[:n], range(n + 1, 1, -1)))
        if total * 10 % 11 % 10 != int(digits[n]):
            return False
    return True


def _luhn_valid(digits):
    total = 0
    for i, d in enumerate(map(int, reversed(digits))):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def sensitive_kinds(text):
    """Personal data found in text: "cpf" (a Brazilian taxpayer number with
    valid check digits) and/or "card" (13-19 digits starting 2-6, the card
    networks' range, passing Luhn - which also skips ISBNs, starting 9).
    ponytail: ~1 in 10 random digit runs pass Luhn and ~1 in 100 pass the CPF
    check, so this flags for a human to look, it never acts on its own."""
    kinds = set()
    if any(_cpf_valid("".join(m.groups())) for m in _CPF.finditer(text)):
        kinds.add("cpf")
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if digits[0] in "23456" and _luhn_valid(digits):
            kinds.add("card")
            break
    return kinds

# Office formats are zips of XML parts: (member glob, tags holding the text).
# pptx has one part per slide (slide1.xml, slide2.xml, ...).
_ODF_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
ZIPPED_XML_FORMATS = {
    ".docx": ("word/document.xml", {"{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"}),
    ".pptx": ("ppt/slides/slide*.xml", {"{http://schemas.openxmlformats.org/drawingml/2006/main}t"}),
    ".odt": ("content.xml", {_ODF_TEXT + "p", _ODF_TEXT + "h"}),
    # Shared strings plus inline strings in the sheets; workbook.xml always
    # matches, so a numbers-only workbook reads as "" instead of an error.
    ".xlsx": ("xl/*.xml", {"{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"}),
}
# With max_chars, at most this many bytes of XML are read per wanted
# character from each part. Measured 2026-12-19 on 15 real Office files: the
# most markup-heavy docx needed 45 KB of XML for 5,000 characters (9 per
# character). Uncapped, a 27 MB xlsx (497 parts, 170 MB of XML) took 5.7 s
# and 585 MB to yield its first 5,000 characters (capped: 0.03 s and 9 MB),
# and a zip bomb had no limit.
XML_BYTES_PER_CHAR = 100

# RTF groups that hold metadata, not document text.
_RTF_SKIP = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "header", "footer",
             "listtable", "listoverridetable", "rsidtbl", "themedata", "latentstyles",
             "datastore", "xmlnstbl", "colorschememapping", "generator"}
_RTF_TOKEN = re.compile(r"\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\(.)|([{}])|([^\\{}]+)", re.S)


def _rtf_to_text(rtf):
    """Plain text of an RTF document: a minimal reader (no dependency) that
    drops metadata groups, decodes \\'hh (cp1252) and \\uN escapes, and turns
    paragraph marks into newlines. Enough for clustering, not for rendering."""
    out, stack, skipping, swallow = [], [], False, 0
    for word, arg, hexcode, symbol, brace, text in _RTF_TOKEN.findall(rtf):
        if brace == "{":
            stack.append(skipping)
        elif brace == "}":
            skipping = stack.pop() if stack else False
        elif symbol == "*" or word in _RTF_SKIP:
            skipping = True
        elif skipping:
            continue
        elif swallow and (hexcode or text):
            # The ANSI fallback right after a \\uN escape.
            swallow -= 1
            if text and len(text) > 1:
                out.append(text[1:].replace("\r", "").replace("\n", ""))
        elif word in ("par", "line", "sect", "page", "row"):
            out.append("\n")
        elif word in ("tab", "cell"):
            out.append("\t")
        elif word == "u" and arg:
            out.append(chr(int(arg) % 65536))
            swallow = 1
        elif hexcode:
            out.append(bytes([int(hexcode, 16)]).decode("cp1252", errors="replace"))
        elif symbol:
            out.append({"~": " ", "_": "-", "-": ""}.get(symbol, symbol))
        elif text:
            out.append(text.replace("\r", "").replace("\n", ""))
    return re.sub(r"[ \t]+", " ", "".join(out)).strip()


def _read_zipped_xml(file_path, pattern, tags, max_chars=None):
    """Text of every `tags` element in the zip members matching `pattern`;
    with max_chars, stops once it has that much, and reads at most
    XML_BYTES_PER_CHAR * max_chars bytes of each member.

    Raises KeyError if no member matches (same as ZipFile.open on a missing
    name), so callers treat it like any other malformed file.
    """
    with zipfile.ZipFile(file_path) as archive:
        members = sorted(
            (name for name in archive.namelist() if fnmatch.fnmatchcase(name, pattern)),
            key=lambda name: int(re.sub(r"\D", "", name) or 0),  # slide2 before slide10
        )
        if not members:
            raise KeyError(pattern)
        texts, length = [], 0
        for member in members:
            # No close(): a member cut short is not an error. Malformed XML
            # within the cap still raises ParseError from read_events.
            parser = ET.XMLPullParser()
            with archive.open(member) as f:
                parser.feed(f.read(max_chars * XML_BYTES_PER_CHAR if max_chars else -1))
            for _, node in parser.read_events():
                if node.tag in tags and (text := "".join(node.itertext())):
                    texts.append(text)
                    length += len(text) + 1
            if max_chars and length >= max_chars:
                break
    return "\n".join(texts)

# Plain text, code and config included: 3 of 184 entries of a real
# Downloads folder (.ics, .asm) went unread, so their names alone placed them.
TEXT_FILES = {".txt", ".md", ".csv", ".tsv", ".xml", ".json", ".yaml", ".yml", ".tex", ".log", ".ics",
              ".srt", ".vtt", ".py", ".c", ".h", ".cpp", ".java", ".js", ".ts", ".sh", ".sql", ".asm", ".s"}
HTML_FILES = {".html", ".htm"}  # saved pages, bank slips: 7 of those 184
# Only the names of the files inside (12 of those 184): what a zip of
# lecture slides or a project's sources is about. Nothing is extracted.
ARCHIVE_FILES = {".zip", ".jar", ".tar", ".tgz", ".gz", ".bz2", ".xz"}
# Read by read_file; the extensions not listed in these three sets are
# clustered by their name only.
READABLE_FILES = {".pdf", ".rtf", *ZIPPED_XML_FORMATS, *TEXT_FILES, *HTML_FILES, *ARCHIVE_FILES}
# Listing a compressed tar decompresses up to each header: stop after this
# much of the file. ponytail: a tar whose first member is bigger than that
# gives one name; a ~0.2 s ceiling on a backup beats reading all of it.
ARCHIVE_READ_BYTES = 64 * 2**20
# read_audio_metadata; of a video, only the sound track is read.
AUDIO_FILES = {".mp3", ".wav", ".flac", ".aac", ".ogg", ".wma", ".m4a", ".aiff", ".opus",
               ".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".wmv"}
IMAGE_FILES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}  # ocr_image, with tesseract


def read_file(file_path, max_chars=None):
    """Text content of a document; with max_chars, only (about) that much
    of its start - PDFs stop extracting pages, and text and Office files
    stop reading once they have it, which is most of the cost on large files.
    Raises on a missing, unreadable, malformed or unsupported file; the
    caller decides whether that is worth a log line."""
    if os.path.getsize(file_path) == 0:  # also raises FileNotFoundError
        logger.info(f"Empty file detected: {file_path}")
        return ""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == '.pdf':
        try:
            with open(file_path, 'rb') as file:
                reader = PdfReader(file)
                text = ""
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text
                    if max_chars and len(text) >= max_chars:
                        break
                if not text:
                    text = _ocr_pdf(reader, max_chars)
                if not text:
                    logger.info(f"No text found in PDF file: {file_path}")
                    return ""
                return _join_spacing_accents(text[:max_chars])
        except PdfReadError as e:
            raise ValueError(f"Invalid PDF format: {file_path}") from e

    # docx/pptx/odt/xlsx are zips of XML parts
    if ext in ZIPPED_XML_FORMATS:
        try:
            text = _read_zipped_xml(file_path, *ZIPPED_XML_FORMATS[ext], max_chars)
        except (zipfile.BadZipFile, KeyError, ET.ParseError) as e:
            raise ValueError(f"Invalid {ext} format: {file_path}") from e
        if not text:
            logger.info(f"No text found in {ext} file: {file_path}")
        return text[:max_chars]

    if ext == '.rtf':
        with open(file_path, 'rb') as file:
            # RTF is 7-bit ASCII; anything else is escaped inside it.
            text = _rtf_to_text(file.read().decode('latin-1'))
        if not text:
            logger.info(f"No text found in RTF file: {file_path}")
        return text[:max_chars]

    if ext in TEXT_FILES or ext in HTML_FILES:
        with open(file_path, 'rb') as file:
            # Up to 4 bytes per character in UTF-8; HTML is mostly markup, like XML.
            per_char = 4 if ext in TEXT_FILES else XML_BYTES_PER_CHAR
            raw_content = file.read(max_chars * per_char if max_chars else -1)
        # chardet is slow on big inputs; the first 64 KB are plenty.
        encoding = chardet.detect(raw_content[:65536])['encoding'] or 'utf-8'
        # "ignore": a capped read can end mid-character.
        text = raw_content.decode(encoding, errors='ignore' if max_chars else 'strict')
        if ext in HTML_FILES:
            page = _HtmlText()
            page.feed(text)
            text = "\n".join(page.parts)
        elif ext == ".ics":  # the events' words: the rest named a folder "Vevent_begin_dtstart"
            text = "\n".join(line.split(":", 1)[1].replace("\\n", " ").replace("\\,", ",")
                             for line in text.splitlines() if line.startswith(("SUMMARY", "DESCRIPTION", "LOCATION")))
        # Same newline handling text mode had (Windows files use \r\n).
        text = text.replace('\r\n', '\n').replace('\r', '\n').strip()
        if not text:
            logger.info(f"No text found in file: {file_path}")
        return text[:max_chars]

    if ext in ARCHIVE_FILES:
        return _archive_names(file_path, max_chars)

    raise ValueError(f"Unsupported file type: {ext}")


class _HtmlText(html.parser.HTMLParser):
    """The text of an HTML page, without its scripts and styles."""

    def __init__(self):
        super().__init__()  # convert_charrefs: &amp; arrives as &
        self.parts, self._hidden = [], 0

    def handle_starttag(self, tag, attrs):
        self._hidden += tag in ("script", "style")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._hidden:
            self._hidden -= 1

    def handle_data(self, data):
        if not self._hidden and data.strip():
            self.parts.append(data.strip())


def _archive_names(file_path, max_chars=None):
    """The names of the files inside a zip (or jar) or tar, one per line, as
    words (see _name_words): a zip lists them in its central directory, a
    tar is read as a stream of headers. "" for a compressed file that isn't
    a tar (a lone .gz)."""
    if zipfile.is_zipfile(file_path):
        with zipfile.ZipFile(file_path) as archive:
            names = archive.namelist()
    else:
        names, length = [], 0
        with open(file_path, "rb") as raw:
            try:
                with tarfile.open(fileobj=raw, mode="r|*") as archive:
                    for member in archive:
                        names.append(member.name)
                        length += len(member.name) + 1
                        if (max_chars and length >= max_chars) or raw.tell() > ARCHIVE_READ_BYTES:
                            break
            except tarfile.ReadError:
                return ""
    # Raw, "reports/utilization.rpt" named a folder "Utilization.rpt_handoff_hier.rpt".
    return "\n".join(words for name in names if (words := _name_words(name)))[:max_chars]


def _name_words(path):
    """A file name as plain words: "receita_pao-de.queijo.txt" -> "receita
    pao de queijo"."""
    return re.sub(r"[\W_]+", " ", os.path.splitext(str(path))[0]).strip()


def create_weighted_text(path, content, path_weight=2):
    # The name as plain words: "receita_pao-de.queijo.txt" -> "receita pao
    # de queijo". The extension is file type, not topic, and glued
    # separators turn a name into one unknown token - for the embedding,
    # and for YAKE, which used to put "feijoada.txt" into folder names.
    name = _name_words(path) or str(path)
    # Space-separated: "a.pdfa.pdf" tokenizes as one unknown blob, so the
    # repetition added noise instead of weight.
    weighted_path = " ".join([name] * path_weight)
    if content is None:
        return weighted_path
    return weighted_path + " " + content

# Speech in audio and video: faster-whisper, pinned like the embedding model.
# One multilingual model detects each file's language; Vosk needed a model
# per language and, under --lang auto, transcribed everything as English.
WHISPER_MODEL = "Systran/faster-whisper-base"
WHISPER_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
# Only the start is transcribed, as only the start of a text is read.
TRANSCRIBE_SECONDS = 60
_SAMPLE_RATE = 16000  # what Whisper takes
_TAGS = ("title", "artist", "album", "genre", "composer")
_whisper = None
# None: detected per file. With one --lang code the analyzer sets it, which
# helps short clips: a 9 s microphone test was taken for English (p 0.31).
speech_language = None


def _whisper_model():
    """The speech model, from the local cache without touching the network
    (as analyzer._load_model); only the first run with audio downloads it."""
    global _whisper
    if _whisper is None:
        # Imported here, not at the top: it imports huggingface_hub, which
        # must come after analyzer sets HF_HUB_DISABLE_TELEMETRY.
        from faster_whisper import WhisperModel
        kwargs = dict(device="cpu", compute_type="int8", revision=WHISPER_REVISION)
        try:
            _whisper = WhisperModel(WHISPER_MODEL, local_files_only=True, **kwargs)
        except OSError:
            logger.info(f"Downloading the speech model once (~150 MB) from huggingface.co: {WHISPER_MODEL}")
            _whisper = WhisperModel(WHISPER_MODEL, **kwargs)
    return _whisper


@functools.cache
def _warn_no_audio():
    logger.warning("Audio and video files are clustered by name only: "
                   "install the [audio] extra to read them")


def read_audio_metadata(file_path):
    """Tags and speech of the first TRANSCRIBE_SECONDS of an audio or video
    file (of a video, its sound track), or None. Raises on a file it can't
    open, like read_file; the caller decides whether that is worth a log line."""
    if not AUDIO_AVAILABLE:
        _warn_no_audio()
        return None
    wanted, have, samples = TRANSCRIBE_SECONDS * _SAMPLE_RATE, 0, []
    with av.open(file_path) as container:
        audio = container.streams.audio[0] if container.streams.audio else None
        # Ogg keeps its tags on the stream; elsewhere a stream's title is a
        # track name ("Audio" in every Kooha recording), not the content's.
        tags = audio.metadata if audio and container.format.name == "ogg" else container.metadata
        tags = {key.lower(): value for key, value in tags.items()}  # Matroska: TITLE
        parts = [tags[key] for key in _TAGS if tags.get(key)]
        if audio:
            # Decoding stops at the cap: a two-hour video costs one minute.
            resampler = av.AudioResampler(format="s16", layout="mono", rate=_SAMPLE_RATE)
            for frame in container.decode(audio):
                for chunk in resampler.resample(frame):
                    samples.append(chunk.to_ndarray().ravel())
                    have += samples[-1].size
                if have >= wanted:
                    break
    if samples:
        pcm = np.concatenate(samples)[:wanted].astype(np.float32) / 32768
        # vad_filter drops silence and music, where Whisper invents sentences.
        # temperature=0: no random retries on hard audio, which gave a 9 s
        # microphone test 4 different texts in 4 runs (and the folders with it).
        segments, info = _whisper_model().transcribe(pcm, language=speech_language, temperature=0,
                                                     vad_filter=True)
        parts += [segment.text.strip() for segment in segments]
        logger.debug(f"Speech in {file_path}: {info.language} ({info.language_probability:.2f})")
    return " ".join(part for part in parts if part) or None
