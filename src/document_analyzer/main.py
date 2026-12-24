import argparse
import os
import logging
import sys
import tomllib
from pathlib import Path

from .analyzer import DocumentAnalyzer
from .organize import organize_files, read_history, undo_organize
from .plan import parse_folders, read_plan, validate_folders, write_plan

logger = logging.getLogger(__name__)

CONFIG_PATH = Path.home() / ".config" / "file-organizer.toml"


def _load_config():
    if not CONFIG_PATH.exists():
        return {}
    try:
        with open(CONFIG_PATH, "rb") as f:
            return tomllib.load(f)
    except (tomllib.TOMLDecodeError, OSError) as e:
        logger.warning(f"Ignoring invalid config file {CONFIG_PATH}: {e}")
        return {}


def _version():
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("document-analyzer")
    except PackageNotFoundError:  # running from a checkout via python -m src...
        return "dev"


def _print_history():
    entries = read_history()
    if not entries:
        print("No runs recorded yet.")
    for e in entries:
        verb = "copied" if e.get("copy") else "moved"
        where = e["source_dir"] if e["source_dir"] == e["target_dir"] else f"{e['source_dir']} -> {e['target_dir']}"
        status = f"undo: organize-files --undo \"{e['manifest']}\"" if os.path.exists(e["manifest"]) else "undone"
        print(f"{e['time']}  {e.get('files') or '?'} files {verb}  {where}\n    {status}")


def parse_args():
    config = _load_config()
    parser = argparse.ArgumentParser(
        description="Cluster and organize files in a directory by content similarity."
    )
    parser.add_argument("path", nargs="?", help="Directory to organize (prompted if omitted)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    parser.add_argument("--history", action="store_true", help="List past runs (newest first) with the command to undo each one")
    parser.add_argument("--target-dir", default=config.get("target_dir"), help="Move organized files here instead of in place")
    parser.add_argument("--dry-run", action="store_true", help="Show the proposed structure without moving files")
    parser.add_argument("-y", "--yes", action="store_true", help="Move files without confirmation prompt")
    parser.add_argument("--path-weight", type=int, default=config.get("path_weight", 2), help="How many times the filename is repeated when weighting embeddings (default: 2)")
    parser.add_argument("--max-clusters", type=int, default=config.get("max_clusters", 10), help="Upper bound on the number of clusters to consider (default: 10)")
    parser.add_argument("--folders", type=parse_folders, metavar="N|NAMES", default=config.get("folders"), help="Exactly N folders instead of picking the number (no Misc), or a comma-separated list of folder names ('Finances, Classes, Recipes') to file every document into the one it resembles most")
    parser.add_argument("--min-files", type=int, default=config.get("min_files", 2), help="Folders with fewer files than this go to Misc instead (default: 2)")
    parser.add_argument("--spaced-names", action="store_true", default=config.get("spaced_names", False), help="Name new folders with spaces ('Solar system') instead of underscores ('Solar_system')")
    parser.add_argument("--keyword-ngram", type=int, default=config.get("keyword_ngram", 2), help="Max n-gram size for YAKE keyword extraction (default: 2)")
    parser.add_argument("--keyword-count", type=int, default=config.get("keyword_count", 5), help="Number of keywords YAKE extracts per cluster, top 2 are used for folder names (default: 5)")
    parser.add_argument("--lang", default=config.get("lang", "auto"), help="Language(s) of your documents: 'auto' (default) detects each file's among en/pt/es/fr/de/it/nl; or a comma-separated list such as 'pt' or 'pt,en' to restrict it. Picks the stopwords for folder names, and centres embeddings per language. Speech in audio and video is detected per file, unless this is a single code")
    parser.add_argument("--misc-threshold", type=float, default=config.get("misc_threshold", 2.0), help="Send to a 'Misc' folder documents farther than mean + N std from their cluster centre, closer to another cluster than their own, or left alone in a cluster; 0 disables Misc (default: 2.0)")
    parser.add_argument("--copy", action="store_true", default=config.get("copy", False), help="Copy files into the organized folders instead of moving them (originals stay put)")
    parser.add_argument("--report", metavar="DIR", help="Save charts of this run (document map, cluster-count selection, similarity heatmap) as PNGs in DIR; needs matplotlib")
    parser.add_argument("--undo", metavar="MANIFEST", help="Undo a previous run using its manifest JSON file ('last' for the latest run not yet undone), moving files back to where they started")
    parser.add_argument("--plan", metavar="FILE", help="Write the proposed folders to FILE as editable text instead of moving anything (implies --dry-run); then edit it and run --apply FILE")
    parser.add_argument("--apply", metavar="FILE", help="Organize as written in a plan file from --plan (no analysis, no model load)")
    parser.add_argument("--ui", action="store_true", help="Open the app: a window to analyze, review, edit and apply (needs Tk, part of Python; on Debian/Ubuntu: apt install python3-tk)")
    parser.add_argument("--theme", choices=("auto", "light", "dark"), default=config.get("theme", "auto"), help="The app's colours: auto follows the system (default), or light / dark")
    parser.add_argument("--into", metavar="DIR", default=config.get("into"), help="File documents into the subfolders DIR already has, when they fit; the rest get new folders in DIR")
    parser.add_argument("--depth", type=int, default=config.get("depth", 3), help="Most folder levels: a folder gets subfolders only when its own split is as clear as the level above's (default: 3; 1 = no subfolders)")
    parser.add_argument("--llm-names", metavar="MODEL", default=config.get("llm_names"), help="Name folders with this model on a local Ollama server (127.0.0.1:11434), one request per folder; keyword names otherwise")
    parser.add_argument("--no-cache", action="store_true", default=config.get("no_cache", False), help="Don't read or write the cache of embeddings and of the text of PDFs, images, audio and video (~/.cache/file-organizer/embeddings.sqlite)")
    parser.add_argument("--include-all", action="store_true", default=config.get("include_all", False), help="Don't skip hidden entries or known noise directories (.git, __pycache__, node_modules, etc.) - process everything")
    parser.add_argument("--exclude", action="append", default=list(config.get("exclude", [])), metavar="PATTERN", help="Glob pattern to skip (e.g. '*.log'); can be given multiple times")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--verbose", action="store_true", default=config.get("verbose", False), help="Show DEBUG-level logging")
    verbosity.add_argument("--quiet", action="store_true", default=config.get("quiet", False), help="Only show WARNING-level logging and above")
    return parser.parse_args()


def main():
    # No console (the windowed .exe, pythonw): stderr is None, and the model
    # download's progress bar (tqdm) crashes writing to it.
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    # A Windows console or pipe may use a legacy code page that can't show
    # the folder icon or a filename's characters; print "?" instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    args = parse_args()

    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s", force=True)

    if args.history:
        _print_history()
        return 0

    if args.undo:
        if args.undo == "last":
            args.undo = next((e["manifest"] for e in read_history() if os.path.exists(e["manifest"])), None)
            if not args.undo:
                logger.error("Nothing to undo: every recorded run is already undone")
                return 1
        try:
            total, skipped = undo_organize(args.undo)
        except Exception as e:
            logger.error(f"Undo failed: {e}")
            return 1
        if skipped:
            print(f"Undo finished with {skipped} entr{'y' if skipped == 1 else 'ies'} skipped; manifest kept at {args.undo}")
        else:
            print(f"Undo complete: {total} entr{'y' if total == 1 else 'ies'} reverted.")
        return 0

    if args.apply:
        try:
            return _apply_plan(args.apply, copy=args.copy, yes=args.yes)
        except (OSError, ValueError) as e:
            logger.error(f"Apply failed: {e}")
            return 1

    path = args.path if args.ui else args.path or input("Select the desired directory to be organized: ")

    try:
        analyzer = DocumentAnalyzer(
            path_weight=args.path_weight,
            max_clusters=args.max_clusters,
            yake_ngram=args.keyword_ngram,
            yake_top=args.keyword_count,
            skip_noise=not args.include_all,
            exclude_patterns=args.exclude,
            lang=args.lang,
            misc_threshold=args.misc_threshold,
            use_cache=not args.no_cache,
            depth=args.depth,
            llm_names=args.llm_names,
            min_files=args.min_files,
            spaced_names=args.spaced_names,
        )
    except Exception as e:
        logger.error(f"Failed to initialize analyzer: {e}")
        return 1

    if args.ui:
        try:
            from .app import run
        except ImportError as e:  # Python built without Tk (Debian/Ubuntu ship it separately)
            logger.error(f"The app needs Tk ({e}). On Debian/Ubuntu: sudo apt install python3-tk")
            return 1
        run(analyzer, path=path, into=args.into, target_dir=args.target_dir, copy=args.copy, folders=args.folders, theme=args.theme)
        return 0

    try:
        folder_structure = analyzer.analyze_directory(path, into=args.into, folders=args.folders)
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        return 1

    sensitive = (analyzer.last_run or {}).get("sensitive", {})
    print("\nOrganized structure:")
    for folder, files in folder_structure.items():
        print(f"\n📂 {folder}:")
        for f in files:
            print(f"   - {f}" + (f"  [sensitive: {', '.join(sensitive[f])}]" if f in sensitive else ""))

    if args.report:
        try:
            from .report import save_report
            saved = save_report(analyzer.last_run, folder_structure, args.report)
        except Exception as e:
            logger.error(f"Report failed: {e}")
            return 1
        print("\nReport saved:\n" + "\n".join(f"   - {p}" for p in saved))

    target = args.into or args.target_dir
    if args.plan:
        last_run = analyzer.last_run or {}
        write_plan(args.plan, folder_structure, path, target or path,
                   scores=last_run.get("scores"), sensitive=last_run.get("sensitive"))
        print(f"\nPlan written to {args.plan} - edit it, then run: organize-files --apply {args.plan}")
        return 0

    if args.dry_run:
        print("\nDry run - no files were moved.")
        return 0

    if not args.yes and not _confirm(args.copy):
        return 0

    _organize(folder_structure, path, target, args.copy)
    return 0


def _organize(folders, source, target, copy):
    manifest = organize_files(folders, source, target, copy=copy)
    if manifest:
        print(f"\nManifest written to {manifest}")
        print(f"Undo with: organize-files --undo {manifest}")


def _confirm(copy):
    verb = "Copy" if copy else "Move"
    if input(f"\n{verb} files as shown above? [y/N]: ").strip().lower() != "y":
        print("Aborted - no files were moved.")
        return False
    return True


def _apply_plan(plan_file, copy=False, yes=False):
    folders, source, target = read_plan(plan_file)
    validate_folders(folders, source)
    print(f"\n{sum(map(len, folders.values()))} files from {source} into {target}:")
    for folder, files in folders.items():
        print(f"   📂 {folder} ({len(files)})")
    if yes or _confirm(copy):
        _organize(folders, source, target, copy)
    return 0


def gui():
    """The file-organizer command (pyproject's gui-scripts: no console
    window on Windows): the app, with the same flags and config file."""
    sys.argv.insert(1, "--ui")
    return main()


if __name__ == "__main__":
    sys.exit(main())