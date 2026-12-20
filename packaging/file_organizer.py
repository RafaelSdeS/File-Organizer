# PyInstaller's entry script for the app (.github/workflows/release.yml):
# it needs a file to run, and main.py's relative imports can't be one.
from document_analyzer.main import gui

raise SystemExit(gui())
