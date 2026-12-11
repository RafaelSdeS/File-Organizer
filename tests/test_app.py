"""The app's window with a mocked analyzer: analyze, edit, apply into a temp
dir, history, undo. Skipped without a display (or without Tk)."""
import logging
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import tkinter as tk
    tk.Tk().destroy()
    from src.document_analyzer import app as app_module
    DISPLAY = True
except Exception:  # no Tk, or no display (headless CI)
    DISPLAY = False

FILES = ["a.txt", "b.txt", "c.txt", "d.txt", "e.txt"]


@unittest.skipUnless(DISPLAY, "needs Tk and a display")
class TestApp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = tmp.name
        for name in FILES:
            with open(os.path.join(self.source, name), "w") as f:
                f.write(f"text of {name}")
        self.analyzer = MagicMock()
        self.analyzer.analyze_directory.side_effect = lambda *a, **kw: {"Alpha": FILES[:4], "Misc": FILES[4:]}
        self.analyzer.last_run = {
            "paths": FILES, "embeddings": np.eye(5),
            "scores": {f: 0.9 for f in FILES}, "sensitive": {"a.txt": ["cpf"]},
            "k_scores": {"chosen": 2, "votes": {"silhouette": 2, "davies_bouldin": 3, "elbow": None}},
        }
        for patcher in (
            patch.object(app_module, "PORTUGUESE", False),
            # Run the background work at once, on this thread.
            patch.object(app_module.App, "_background", lambda self, work, done: done(work())),
            patch("src.document_analyzer.analyzer.HISTORY_PATH", os.path.join(self.source, "history.jsonl")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(logging.getLogger("src.document_analyzer").setLevel, logging.NOTSET)  # the app raises it to INFO
        self.app = app_module.App(self.analyzer, path=self.source)
        self.addCleanup(self.app.destroy)

    def children(self, folder):
        return [iid[2:] for iid in self.app.tree.get_children("d/" + folder)]

    def test_analysis_fills_the_folder_list(self):
        self.assertEqual(self.children("Alpha"), FILES[:4])
        self.assertEqual(self.app.tree.set("f/a.txt", "flags"), "CPF")
        self.assertIn("5 files into 2 folders", self.app.summary.cget("text"))
        buttons = [b.cget("text") for b in self.app.suggest_box.winfo_children() if isinstance(b, tk.ttk.Button)]
        self.assertEqual(buttons, ["2 (suggested)", "3"])

    def test_move_rename_apply_and_undo(self):
        self.app.move(["e.txt"], "Alpha")
        self.app.rename("Alpha", "Docs")
        self.app.move(["d.txt"], app_module.LEFT)  # left where it is
        with patch.object(app_module.messagebox, "askyesno", return_value=True):
            self.app.apply()
        self.assertEqual(sorted(os.listdir(os.path.join(self.source, "Docs"))), sorted(["a.txt", "b.txt", "c.txt", "e.txt", ".file_organizer_created"]))
        self.assertTrue(os.path.exists(os.path.join(self.source, "d.txt")))

        window, table, undo = self.app.show_history()
        manifest = table.get_children()[0]
        table.focus(manifest)
        with patch.object(app_module.messagebox, "askyesno", return_value=True):
            undo()
        window.destroy()
        self.assertTrue(all(os.path.exists(os.path.join(self.source, f)) for f in FILES))
        self.assertFalse(os.path.exists(os.path.join(self.source, "Docs")))

    def test_apply_refuses_a_folder_that_escapes_the_target(self):
        self.app.rename("Alpha", "../x")
        with patch.object(app_module.messagebox, "showerror") as error, \
             patch.object(app_module.messagebox, "askyesno", return_value=True):
            self.app.apply()
        error.assert_called_once()
        self.assertEqual(sorted(f for f in os.listdir(self.source) if f.endswith(".txt")), FILES)

    def test_renaming_onto_an_existing_folder_merges_them(self):
        self.app.rename("Misc", "Alpha")
        self.assertEqual(list(self.app.plan["folders"]), ["Alpha"])
        self.assertEqual(sorted(self.app.plan["folders"]["Alpha"]), FILES)

    def test_split_replaces_the_folder_in_place(self):
        self.analyzer.split_folder.return_value = ({"Alpha/One": FILES[:2], "Alpha/Two": FILES[2:4]}, {})
        self.app.split("Alpha")
        self.analyzer.split_folder.assert_called_once_with("Alpha", FILES[:4])
        self.assertEqual(list(self.app.plan["folders"]), ["Alpha/One", "Alpha/Two", "Misc"])

    def test_status_shows_the_pipelines_progress(self):
        logging.getLogger("src.document_analyzer.embed").info("Embedded 4 of 25...")
        self.assertEqual(self.app.progress.message, "Embedded 4 of 25...")


if __name__ == "__main__":
    unittest.main()
