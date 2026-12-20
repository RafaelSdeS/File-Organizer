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
            "contents": [f"read once: {f}" for f in FILES],  # unlike the files on disk
            "k_scores": {"chosen": 2, "votes": {"silhouette": 2, "davies_bouldin": 3, "elbow": None}},
        }
        for patcher in (
            patch.object(app_module, "PORTUGUESE", False),
            # Run the background work at once, on this thread.
            patch.object(app_module.App, "_background", lambda self, work, done, **kw: done(work())),
            patch("src.document_analyzer.organize.HISTORY_PATH", os.path.join(self.source, "history.jsonl")),
            patch.object(app_module, "THEME_PATH", os.path.join(self.source, "state", "theme")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(logging.getLogger("src.document_analyzer").setLevel, logging.NOTSET)  # the app raises it to INFO
        self.app = app_module.App(self.analyzer, path=self.source, theme="light")
        self.addCleanup(self.app.destroy)

    def children(self, folder):
        return [iid[2:] for iid in self.app.tree.get_children("d/" + folder)]

    def test_analysis_fills_the_folder_list(self):
        self.assertEqual(self.children("Alpha"), FILES[:4])
        self.assertEqual(self.app.tree.item("f/a.txt", "text"), " a.txt   ⚠ CPF")
        self.assertEqual(self.app.summary.cget("text"), "5 files → 2 folders")
        self.assertEqual(self.app._preview("a.txt"), "read once: a.txt")  # the analysis's text, not the disk's
        buttons = [b.cget("text") for b in self.app.suggest_box.winfo_children() if isinstance(b, tk.ttk.Radiobutton)]
        self.assertEqual(buttons, ["2 (suggested)", "3"])
        self.assertEqual(self.app.k_var.get(), 2)  # the one in use is the selected one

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

    def test_dropping_on_a_file_or_folder_row_moves_to_that_folder(self):
        self.app.move(["d.txt"], app_module.LEFT)
        self.assertEqual(self.app._drop_target("f/b.txt"), "Alpha")
        self.assertEqual(self.app._drop_target("d/Misc"), "Misc")
        self.assertEqual(self.app._drop_target("f/d.txt"), app_module.LEFT)  # "left where they are"
        self.assertIsNone(self.app._drop_target(""))  # below the last row

    def test_move_to_menu_lists_the_folders_and_leaving_it(self):
        menu = self.app._move_menu(self.app)
        labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1) if menu.type(i) == "command"]
        self.assertEqual(labels, ["Alpha", "Misc", "Leave where it is"])

    def test_the_weakest_fit_is_marked_and_listed_first(self):
        self.analyzer.last_run["scores"] = {**{f: 0.9 for f in FILES}, "c.txt": 0.2}
        self.app.analyze()
        self.assertEqual(self.app.tree.item("f/c.txt", "tags"), ("weak",))
        self.assertEqual(self.app.tree.item("f/a.txt", "tags"), "")
        self.assertEqual(self.children("Alpha")[0], "c.txt")

    def test_apply_button_says_what_it_will_do(self):
        self.assertEqual(self.app.apply_button.cget("text"), "Move 5 files")
        self.app.copy_var.set(True)
        self.assertEqual(self.app.apply_button.cget("text"), "Copy 5 files")

    def test_dark_theme_recolours_the_plain_tk_widgets(self):
        self.app.toggle_theme()
        dark = app_module.PALETTES["dark"]["surface"]
        self.assertEqual((self.app.map.cget("background"), self.app.details.cget("background")), (dark, dark))
        self.assertTrue(self.app.tree.exists("f/a.txt"))  # re-rendered with the new colours

    def test_the_theme_picked_with_the_button_is_remembered(self):
        self.app.toggle_theme()
        with patch.object(app_module, "_system_dark", return_value=False):
            again = app_module.App(self.analyzer, theme="auto")
            self.addCleanup(again.destroy)
            self.assertEqual(again.theme, "dark")
            explicit = app_module.App(self.analyzer, theme="light")  # --theme still wins
            self.addCleanup(explicit.destroy)
            self.assertEqual(explicit.theme, "light")

    def test_status_shows_the_pipelines_progress(self):
        logging.getLogger("src.document_analyzer.embed").info("Embedded 4 of 25...")
        self.assertEqual(self.app.progress.message, "Embedded 4 of 25...")


@unittest.skipUnless(DISPLAY, "needs Tk to import the app")
class TestSystemDark(unittest.TestCase):
    def kde(self, background):
        config = tempfile.TemporaryDirectory()
        self.addCleanup(config.cleanup)
        with open(os.path.join(config.name, "kdeglobals"), "w", encoding="utf-8") as f:
            f.write(f"[General]\nColorScheme=Whatever\n\n[Colors:Window]\nBackgroundNormal={background}\n")
        env = {"XDG_CURRENT_DESKTOP": "KDE", "XDG_CONFIG_HOME": config.name}
        with patch.dict(os.environ, env), patch.object(app_module.sys, "platform", "linux"):
            return app_module._system_dark()

    def test_kde_follows_the_window_colour_not_the_scheme_name(self):
        self.assertTrue(self.kde("32,35,38"))  # Breeze Dark
        self.assertFalse(self.kde("239,240,241"))  # Breeze


class TestSquarify(unittest.TestCase):
    """The treemap's layout: no Tk needed."""

    def test_cells_tile_the_box_without_overlapping(self):
        sizes = [500, 300, 120, 80, 80, 30, 10, 1, 0]
        cells = app_module._squarify(sizes, 10, 20, 300, 200) if DISPLAY else None
        if cells is None:
            self.skipTest("needs Tk to import the app")
        self.assertEqual(len(cells), len(sizes))
        self.assertAlmostEqual(sum(w * h for _, _, w, h in cells), 300 * 200, places=3)
        for x, y, w, h in cells:
            self.assertTrue(10 - 1e-6 <= x and x + w <= 310 + 1e-6 and 20 - 1e-6 <= y and y + h <= 220 + 1e-6)
        for i, (x1, y1, w1, h1) in enumerate(cells):
            for x2, y2, w2, h2 in cells[i + 1:]:
                overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2)) * max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                self.assertLess(overlap, 1e-6)
        big = cells[0]
        self.assertLess(max(big[2], big[3]) / min(big[2], big[3]), 3)  # squarish, not a sliver


if __name__ == "__main__":
    unittest.main()
