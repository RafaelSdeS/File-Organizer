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

    manifest, manifest_path = [], None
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
                        manifest.append({"source": source_path, "destination": destination_path})
                    else:
                        # Documents can be whole subfolders, not just files.
                        if os.path.isdir(source_path):
                            shutil.copytree(source_path, destination_path, symlinks=True)
                        else:
                            shutil.copy2(source_path, destination_path)
                        manifest.append({"source": source_path, "destination": destination_path, "copy": True})
                except Exception as e:
                    logger.error(f"Error while {'copying' if copy else 'moving'} {file}: {str(e)}")
    finally:
        # Written even when the loop stops early (Ctrl-C, an error, the app
        # closed mid-apply): the files already moved must stay undoable.
        # ponytail: a SIGKILL or power loss mid-run still leaves no manifest;
        # append one line per move if that ever happens.
        if manifest:
            # mkstemp: a unique name (O_EXCL), so two runs in the same second
            # never overwrite each other's manifest. 0600, like the cache.
            fd, manifest_path = tempfile.mkstemp(
                prefix=f"{MANIFEST_PREFIX}{datetime.now():%Y%m%d-%H%M%S}-", suffix=".json", dir=target_dir)
            with os.fdopen(fd, "w") as f:
                json.dump(manifest, f, indent=2)
            _record_history({
                "time": datetime.now().isoformat(timespec="seconds"),
                "source_dir": os.path.abspath(source_dir),
                "target_dir": os.path.abspath(target_dir),
                "manifest": os.path.abspath(manifest_path),
                "files": len(manifest),
                "copy": copy,
            })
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
    entries = []
    with open(HISTORY_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries[::-1]


def undo_organize(manifest_path):
    """Reverses a previous organize_files run using its manifest JSON, and
    returns (entries in the manifest, entries skipped).

    Moved entries go back to their source. Copied entries are deleted, but
    only while the original still exists - never the last copy - and the
    copy is unchanged since, so an edit made in it is never lost. Afterwards,
    cluster folders holding nothing but the marker are removed, and so is the
    manifest itself if every entry was undone (kept otherwise, for a retry).
    """
    with open(manifest_path) as f:
        manifest = json.load(f)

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
