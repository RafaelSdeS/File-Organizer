"""Moving files into the planned folders, undoing it, and the run history.

No model and no clustering here: applying a plan (--apply, the app) and
undoing a run only touch the filesystem.
"""
import filecmp
import json
import logging
import os
import shutil
import tempfile
from datetime import datetime

logger = logging.getLogger(__name__)

# Dropped into every cluster folder organize_files creates, so a later run
# recognizes and skips its own output instead of re-clustering it.
ORGANIZED_MARKER = ".file_organizer_created"
MANIFEST_PREFIX = ".file_organizer_manifest_"
# One JSON line per organize run, for --history (manifests live next to
# the files they moved, so there is otherwise no single place to list them).
HISTORY_PATH = os.path.join(
    os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state"),
    "file-organizer", "history.jsonl",
)


def organize_files(folder_structure, source_dir, target_dir=None, copy=False):
    """Move (or copy) each file into its folder under target_dir (default:
    source_dir). Never overwrites. Returns the manifest's path, which
    undo_organize reverses, or None if nothing moved."""
    target_dir = target_dir or source_dir

    logger.info(f"Creating directories in: {target_dir}")
    os.makedirs(target_dir, exist_ok=True)
    for folder_name in folder_structure:
        # Level by level, for "Parent/Child" folders. Only a folder
        # created here gets the marker (so a later run on the same
        # directory skips it): with --into the destinations are the
        # user's own folders, which a later run must still see.
        folder_path = target_dir
        for part in folder_name.split("/"):
            folder_path = os.path.join(folder_path, part)
            if not os.path.isdir(folder_path):
                os.mkdir(folder_path)
                with open(os.path.join(folder_path, ORGANIZED_MARKER), "w"):
                    pass

    manifest_path, log, moved = None, None, 0
    history = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "source_dir": os.path.abspath(source_dir),
        "target_dir": os.path.abspath(target_dir),
        "copy": copy,
    }
    try:
        for folder_name, files in folder_structure.items():
            target_folder = os.path.join(target_dir, folder_name)
            for file in files:
                source_path = os.path.join(source_dir, file)
                if not os.path.exists(source_path):
                    continue

                destination_path = os.path.join(target_folder, file)
                # shutil.move -> os.rename on POSIX silently clobbers an
                # existing destination with no error, so check first
                # instead of relying on FileExistsError (Windows-only).
                # lexists: a dangling symlink is taken too (rename would
                # replace it, copy2 would write through it).
                if os.path.lexists(destination_path):
                    logger.warning(f"'{file}' already exists in {target_folder}, skipping to avoid overwriting it.")
                    continue

                try:
                    if not copy:
                        shutil.move(source_path, destination_path)
                    elif os.path.isdir(source_path):  # documents can be whole subfolders
                        shutil.copytree(source_path, destination_path, symlinks=True)
                    else:
                        shutil.copy2(source_path, destination_path)
                except Exception as e:
                    logger.error(f"Error while {'copying' if copy else 'moving'} {file}: {str(e)}")
                    continue

                if log is None:
                    # mkstemp: a unique name (O_EXCL), so two runs in the same
                    # second never share a manifest. 0600, like the cache.
                    fd, manifest_path = tempfile.mkstemp(
                        prefix=f"{MANIFEST_PREFIX}{datetime.now():%Y%m%d-%H%M%S}-", suffix=".json", dir=target_dir)
                    log = os.fdopen(fd, "w", encoding="utf-8")
                    history["manifest"] = os.path.abspath(manifest_path)
                    _record_history({**history, "files": None})  # so --undo last finds a run that never ends
                # One line per move, flushed before the next one: whatever stops
                # the run (Ctrl-C, an error, a killed app, even SIGKILL), every
                # file already moved is in the manifest. ponytail: no fsync, so a
                # power loss can still cut the last lines; fsync per move if
                # that ever matters.
                entry = {"source": source_path, "destination": destination_path}
                log.write(json.dumps({**entry, "copy": True} if copy else entry) + "\n")
                log.flush()
                moved += 1
    finally:
        if log:
            log.close()
            _record_history({**history, "files": moved})
    return manifest_path


def _record_history(entry):
    # A convenience log: failing to write it must never fail the run.
    try:
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as e:
        logger.warning(f"Could not record this run in {HISTORY_PATH}: {e}")


def read_history():
    """Past organize runs, newest first (malformed lines skipped)."""
    if not os.path.exists(HISTORY_PATH):
        return []
    runs = {}
    with open(HISTORY_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            # A run writes a line when it starts moving and another when it
            # ends: one entry per manifest, in start order, with the last values.
            runs[entry.get("manifest")] = entry
    return list(runs.values())[::-1]


def read_manifest(path):
    """A manifest's entries: one JSON object per line, appended as each file
    moved (a line cut short by a crash is skipped), or a JSON list in
    manifests written before that."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.lstrip().startswith("["):
        return json.loads(text)
    entries = []
    for line in text.splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def undo_organize(manifest_path):
    """Reverses a previous organize_files run using its manifest, and
    returns (entries in the manifest, entries skipped).

    Moved entries go back to their source. Copied entries are deleted, but
    only while the original still exists - never the last copy - and the
    copy is unchanged since, so an edit made in it is never lost. Afterwards,
    cluster folders holding nothing but the marker are removed, and so is the
    manifest itself if every entry was undone (kept otherwise, for a retry).
    """
    manifest = read_manifest(manifest_path)

    skipped = 0
    for entry in manifest:
        source, destination = entry["source"], entry["destination"]

        if not os.path.exists(destination):
            logger.warning(f"'{destination}' not found, skipping.")
            skipped += 1
            continue

        if entry.get("copy"):
            if not os.path.exists(source):
                logger.warning(f"Original '{source}' is gone, keeping its copy '{destination}'.")
                skipped += 1
                continue
            if not _unchanged(source, destination):
                logger.warning(f"'{destination}' changed since it was copied, keeping it.")
                skipped += 1
                continue
            if os.path.isdir(destination) and not os.path.islink(destination):
                shutil.rmtree(destination)
            else:
                os.remove(destination)
            logger.info(f"Removed copy: {destination}")
            continue

        if os.path.lexists(source):
            logger.warning(f"'{source}' already exists, skipping restore of '{destination}'.")
            skipped += 1
            continue

        os.makedirs(os.path.dirname(source) or ".", exist_ok=True)
        shutil.move(destination, source)
        logger.info(f"Restored: {destination} -> {source}")

    # Walk up from each destination folder, so a "Parent/Child" tree goes
    # once its last child does. Stops at the first folder holding anything
    # else - a folder the tool didn't create has no marker, so it never goes.
    for folder in {os.path.dirname(entry["destination"]) for entry in manifest}:
        while os.path.isdir(folder) and os.listdir(folder) == [ORGANIZED_MARKER]:
            os.remove(os.path.join(folder, ORGANIZED_MARKER))
            os.rmdir(folder)
            folder = os.path.dirname(folder)

    if not skipped:
        os.remove(manifest_path)
    return len(manifest), skipped


def _unchanged(original, copy):
    """True if copy (a file or a whole subfolder) still matches original, so
    undo can delete it without losing an edit."""
    # copy2/copytree keep mtimes, so an untouched copy matches on stat alone;
    # bytes are compared only when the stat differs.
    if os.path.isdir(copy) and not os.path.islink(copy):
        c = filecmp.dircmp(original, copy, ignore=[])  # the default ignores .git, __pycache__...
        return not (c.left_only or c.right_only or c.diff_files or c.funny_files or c.common_funny) \
            and all(_unchanged(os.path.join(original, d), os.path.join(copy, d)) for d in c.common_dirs)
    return filecmp.cmp(original, copy)
