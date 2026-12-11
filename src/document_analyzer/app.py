"""--ui: the same pipeline in a native window (tkinter, part of Python).

Nothing is served and nothing listens on a port: the window calls the
analyzer directly. The analysis runs in a worker thread (Tk isn't
thread-safe), which hands its result back through a queue the window polls.
"""
import locale
import logging
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .analyzer import MISC_FOLDER, _read_content, organize_files, read_history, undo_organize
from .plan import parse_folders, validate_folders

logger = logging.getLogger(__name__)

LEFT = "\0left"  # the files the user chose to leave where they are; never a real folder name
HIGHLIGHT, MUTED_DOT = "#2a6fdb", "#b9b9b9"

# The window speaks Portuguese to a Portuguese system. Messages from the
# pipeline (errors, progress) stay in English.
PT = {
    "File Organizer": "Organizador de Arquivos",
    "Folder to organize": "Pasta a organizar",
    "Into existing folders (optional)": "Em pastas que já existem (opcional)",
    "Folders": "Pastas",
    "Empty: picks the number · 5 · Finances, Recipes": "Vazio: escolhe o número · 5 · Finanças, Receitas",
    "Choose…": "Escolher…",
    "Analyze": "Analisar",
    "Folder / file": "Pasta / arquivo",
    "Similarity": "Semelhança",
    "Personal data": "Dados pessoais",
    "Move to:": "Mover para:",
    "Move": "Mover",
    "Rename…": "Renomear…",
    "Split": "Dividir",
    "New folder name": "Nome da nova pasta",
    "Add folder": "Adicionar pasta",
    "Map": "Mapa",
    "Each dot is a file, placed by content similarity. Click one to select its folder; hollow dots are in Misc.":
        "Cada ponto é um arquivo, posicionado pela semelhança de conteúdo. Clique num para selecionar a pasta; pontos vazados estão em Misc.",
    "Copy instead of move": "Copiar em vez de mover",
    "Apply": "Aplicar",
    "History…": "Histórico…",
    "History": "Histórico",
    "Folder name": "Nome da pasta",
    "Rename folder": "Renomear pasta",
    "Left where they are": "Ficam onde estão",
    "(leave where it is)": "(deixar onde está)",
    "{n} files": "{n} arquivos",
    "{n} files into {f} folders in {dir}": "{n} arquivos em {f} pastas em {dir}",
    "Number of folders:": "Número de pastas:",
    "{k} (suggested)": "{k} (sugerido)",
    "(no text: grouped by its name only)": "(sem texto: agrupado só pelo nome)",
    "Choose a folder to organize.": "Escolha uma pasta para organizar.",
    "Analyzing… the first run on a big folder can take a few minutes.":
        "Analisando… a primeira vez numa pasta grande pode levar alguns minutos.",
    "Analyzing…": "Analisando…",
    "Review the folders: rename them, move files (doubtful files come first), then Apply.":
        "Revise as pastas: renomeie, mova arquivos (os duvidosos vêm primeiro) e clique em Aplicar.",
    "Select files in the list first.": "Selecione arquivos na lista primeiro.",
    "Select a folder first.": "Selecione uma pasta primeiro.",
    "A folder needs 4 or more files to split.": "Uma pasta precisa de 4 ou mais arquivos para ser dividida.",
    "Splitting {name}…": "Dividindo {name}…",
    "Split {name} into {n} folders.": "{name} dividida em {n} pastas.",
    "Copy {n} files into {f} folders in {dir}?": "Copiar {n} arquivos para {f} pastas em {dir}?",
    "Move {n} files into {f} folders in {dir}?": "Mover {n} arquivos para {f} pastas em {dir}?",
    "Done. You can undo it from History.": "Pronto. Dá para desfazer pelo Histórico.",
    "Nothing was moved.": "Nada foi movido.",
    "When": "Quando",
    "Files": "Arquivos",
    "Where": "Onde",
    "copied": "copiados",
    "moved": "movidos",
    "undone": "desfeito",
    "Undo": "Desfazer",
    "Put these files back where they were?": "Devolver estes arquivos para onde estavam?",
    "Undone.": "Desfeito.",
    "Partly undone: some files were skipped (see the log).": "Desfeito em parte: alguns arquivos foram pulados (veja o log).",
}


def _portuguese():
    for var in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        if os.environ.get(var):
            return os.environ[var].lower().startswith("pt")
    return (locale.getlocale()[0] or "").lower().startswith(("pt", "portuguese"))  # Windows: "Portuguese_Brazil"


PORTUGUESE = _portuguese()


def t(text, **values):
    return ((PT.get(text) if PORTUGUESE else None) or text).format(**values)


class _Progress(logging.Handler):
    """Keeps the package's latest INFO line ("Embedded 200 of 2000...") for
    the status line."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.message = ""

    def emit(self, record):
        self.message = record.getMessage()


def _map_points(paths, embeddings):
    """[(file, x, y)] for the map, or [] when there's no map to draw."""
    if len(paths) < 3:
        return []
    from .report import tsne_xy
    try:
        xy = tsne_xy(embeddings)
    except Exception as e:  # the map is a nicety; never fail the analysis for it
        logger.warning(f"app: no map: {e}")
        return []
    return [(p, float(x), float(y)) for p, (x, y) in zip(paths, xy)]


class App(tk.Tk):
    def __init__(self, analyzer, path=None, into=None, target_dir=None, copy=False, folders=None):
        super().__init__()
        self.analyzer, self.target_dir = analyzer, target_dir
        self.plan = None  # the last analysis: folders, scores, sensitive, map, source, target, suggest
        self.left, self.previews, self.suggest = [], {}, None
        self.jobs, self.busy = queue.Queue(), False
        self.progress = _Progress()
        package = logging.getLogger(__package__)
        package.addHandler(self.progress)
        if not package.isEnabledFor(logging.INFO):  # --quiet: the status line still needs the progress
            package.setLevel(logging.INFO)

        self.title(t("File Organizer"))
        self.geometry("1000x700")
        self.minsize(720, 480)
        style = ttk.Style(self)
        if style.theme_use() == "default":  # Linux's default theme looks dated; Windows/macOS keep theirs
            style.theme_use("clam")

        self.path_var = tk.StringVar(value=path or "")
        self.into_var = tk.StringVar(value=into or "")
        self.folders_var = tk.StringVar(value=", ".join(folders) if isinstance(folders, list) else str(folders or ""))
        self.copy_var = tk.BooleanVar(value=copy)
        self.status_var = tk.StringVar()
        self._build()
        self.after(100, self._poll)
        if path:
            self.analyze()

    # --- layout ---------------------------------------------------------

    def _build(self):
        top = ttk.Frame(self, padding=(10, 10, 10, 4))
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        for row, (label, var) in enumerate(((t("Folder to organize"), self.path_var),
                                            (t("Into existing folders (optional)"), self.into_var))):
            ttk.Label(top, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
            entry = ttk.Entry(top, textvariable=var)
            entry.grid(row=row, column=1, sticky="ew", pady=2)
            entry.bind("<Return>", lambda e: self.analyze())
            ttk.Button(top, text=t("Choose…"), command=lambda v=var: self._choose(v)).grid(row=row, column=2, padx=(6, 0))
        ttk.Label(top, text=t("Folders")).grid(row=2, column=0, sticky="w", pady=2)
        folders_row = ttk.Frame(top)
        folders_row.grid(row=2, column=1, columnspan=2, sticky="ew")
        # Pack's first come, first served: right-hand buttons go first, so
        # long text beside them is what gets cut, not the buttons.
        self.analyze_button = ttk.Button(folders_row, text=t("Analyze"), command=self.analyze)
        self.analyze_button.pack(side="right")
        entry = ttk.Entry(folders_row, textvariable=self.folders_var, width=28)
        entry.pack(side="left")
        entry.bind("<Return>", lambda e: self.analyze())
        ttk.Label(folders_row, text=t("Empty: picks the number · 5 · Finances, Recipes"), foreground="gray40").pack(side="left", padx=8)

        status = ttk.Frame(self, padding=(10, 0))
        status.pack(fill="x")
        self.bar = ttk.Progressbar(status, mode="determinate", length=120)
        self.bar.pack(side="right")
        self.status_label = ttk.Label(status, textvariable=self.status_var, anchor="w")
        self.status_label.pack(side="left", fill="x", expand=True)
        self.suggest_box = ttk.Frame(self, padding=(10, 4, 10, 0))
        self.suggest_box.pack(fill="x")

        bottom = ttk.Frame(self, padding=10)
        bottom.pack(side="bottom", fill="x")
        self.apply_button = ttk.Button(bottom, text=t("Apply"), command=self.apply, state="disabled")
        self.apply_button.pack(side="right")
        ttk.Button(bottom, text=t("History…"), command=self.show_history).pack(side="right", padx=6)
        ttk.Checkbutton(bottom, text=t("Copy instead of move"), variable=self.copy_var).pack(side="left")
        self.summary = ttk.Label(bottom, foreground="gray30")
        self.summary.pack(side="left", padx=12)

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=10)
        folders_tab = ttk.Frame(tabs, padding=6)
        tabs.add(folders_tab, text=t("Folders"))
        tools = ttk.Frame(folders_tab)
        tools.pack(fill="x", pady=(0, 6))
        # Grid: the two text fields take up (or give up) the width, never the buttons.
        self.move_to = ttk.Combobox(tools, state="readonly", width=12)
        self.split_button = ttk.Button(tools, text=t("Split"), command=self.split)
        self.new_folder = tk.StringVar()
        new = ttk.Entry(tools, textvariable=self.new_folder, width=10)
        new.bind("<Return>", lambda e: self.add_folder())
        row = (ttk.Label(tools, text=t("Move to:")), self.move_to, ttk.Button(tools, text=t("Move"), command=self.move),
               ttk.Button(tools, text=t("Rename…"), command=self.rename), self.split_button,
               new, ttk.Button(tools, text=t("Add folder"), command=self.add_folder))
        for column, widget in enumerate(row):
            widget.grid(row=0, column=column, sticky="ew", padx=(0, 4))
        tools.columnconfigure(1, weight=3)
        tools.columnconfigure(5, weight=2)

        panes = ttk.PanedWindow(folders_tab, orient="horizontal")
        panes.pack(fill="both", expand=True)
        tree_box = ttk.Frame(panes)
        self.tree = ttk.Treeview(tree_box, columns=("score", "flags"), selectmode="extended")
        self.tree.heading("#0", text=t("Folder / file"))
        self.tree.heading("score", text=t("Similarity"))
        self.tree.heading("flags", text=t("Personal data"))
        self.tree.column("score", width=115, anchor="e", stretch=False)
        self.tree.column("flags", width=140, stretch=False)
        scroll = ttk.Scrollbar(tree_box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._show_preview())
        self.tree.bind("<Double-1>", lambda e: self.rename() if self.tree.focus().startswith("d/") else None)
        self.tree.bind("<F2>", lambda e: self.rename())
        panes.add(tree_box, weight=3)
        self.preview = tk.Text(panes, wrap="word", width=40, state="disabled", relief="flat", padx=8, pady=6, font="TkDefaultFont")
        panes.add(self.preview, weight=2)

        map_tab = ttk.Frame(tabs, padding=6)
        tabs.add(map_tab, text=t("Map"))
        ttk.Label(map_tab, text=t("Each dot is a file, placed by content similarity. Click one to select its folder; hollow dots are in Misc."),
                  foreground="gray30", wraplength=700).pack(anchor="w")
        self.map = tk.Canvas(map_tab, background="white", highlightthickness=0)
        self.map.pack(fill="both", expand=True, pady=(6, 0))
        self.map.bind("<Configure>", lambda e: self._draw_map())

    def destroy(self):
        logging.getLogger(__package__).removeHandler(self.progress)
        super().destroy()

    def _choose(self, var):
        folder = filedialog.askdirectory(parent=self, initialdir=os.path.expanduser(var.get() or "~"))
        if folder:
            var.set(folder)

    def _status(self, text, error=False):
        self.status_var.set(text)
        self.status_label.configure(foreground="#b00020" if error else "")

    # --- background work --------------------------------------------------

    def _background(self, work, done):
        """Run work() in a thread; done(result) runs back on the Tk thread."""
        self.busy = True
        self.progress.message = ""
        self.bar.configure(mode="indeterminate")
        self.bar.start(12)
        for button in (self.analyze_button, self.apply_button, self.split_button):
            button.state(["disabled"])

        def run():
            try:
                self.jobs.put((done, work(), None))
            except Exception as e:  # shown in the window; the app keeps running
                self.jobs.put((done, None, e))
        threading.Thread(target=run, daemon=True).start()

    def _poll(self):
        if self.busy and self.progress.message:
            self._status(f"{t('Analyzing…')} {self.progress.message}")
        try:
            while True:
                done, result, error = self.jobs.get_nowait()
                self.busy = False
                self.bar.stop()
                self.bar.configure(mode="determinate", value=0)
                self.analyze_button.state(["!disabled"])
                self.split_button.state(["!disabled"])
                if self.plan:
                    self.apply_button.state(["!disabled"])
                if error:
                    self._status(str(error), error=True)
                else:
                    done(result)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # --- analysis ---------------------------------------------------------

    def analyze(self):
        if self.busy:
            return
        source = os.path.expanduser(self.path_var.get().strip())
        if not source:
            return self._status(t("Choose a folder to organize."), error=True)
        into = os.path.expanduser(self.into_var.get().strip()) or None
        try:
            folders = parse_folders(self.folders_var.get())
        except ValueError as e:
            return self._status(str(e), error=True)
        self._status(t("Analyzing… the first run on a big folder can take a few minutes."))
        self._background(lambda: self._analyze(source, into, folders), self._analyzed)

    def _analyze(self, source, into, folders):
        """In the worker thread: the analysis, and the map (t-SNE takes a while too)."""
        structure = self.analyzer.analyze_directory(source, into=into, folders=folders)
        last_run = self.analyzer.last_run
        k_scores = last_run["k_scores"]  # None when the user fixed the folders
        return {
            "folders": {name: list(files) for name, files in structure.items()},
            "scores": dict(last_run["scores"]),
            "sensitive": last_run["sensitive"],
            "map": _map_points(last_run["paths"], last_run["embeddings"]),
            "source": source,
            "target": into or self.target_dir or source,
            # The chosen k and each metric's own pick, as buttons.
            "suggest": k_scores and {"chosen": k_scores["chosen"],
                                     "options": sorted({k_scores["chosen"], *(k for k in k_scores["votes"].values() if k)})},
        }

    def _analyzed(self, plan):
        self.plan = plan
        if plan["suggest"]:  # a fixed number of folders brings none: keep the last
            self.suggest = plan["suggest"]
        self.left, self.previews = [], {}
        self.apply_button.state(["!disabled"])
        self.render()
        self._status(t("Review the folders: rename them, move files (doubtful files come first), then Apply."))

    # --- the folder list --------------------------------------------------

    def render(self):
        selection, focus = self.tree.selection(), self.tree.focus()
        self.tree.delete(*self.tree.get_children())
        folders = self.plan["folders"]
        scores, sensitive = self.plan["scores"], self.plan["sensitive"]
        groups = list(folders.items()) + ([(LEFT, self.left)] if self.left else [])
        for name, files in groups:
            label = t("Left where they are") if name == LEFT else name
            folder = self.tree.insert("", "end", iid="d/" + name, text=f"📂 {label}", values=(t("{n} files", n=len(files)), ""), open=True)
            for file in sorted(files, key=lambda f: scores.get(f, 1)):
                score = scores.get(file)
                self.tree.insert(folder, "end", iid="f/" + file, text=file,
                                 values=("" if score is None else f"{score:.2f}", ", ".join(sensitive.get(file, [])).upper()))
        self.tree.selection_set([iid for iid in selection if self.tree.exists(iid)])
        if self.tree.exists(focus):
            self.tree.focus(focus)
        self.move_to.configure(values=list(folders) + [t("(leave where it is)")])
        moved = sum(len(files) for files in folders.values())
        used = sum(1 for files in folders.values() if files)
        self.summary.configure(text=t("{n} files into {f} folders in {dir}", n=moved, f=used, dir=self.plan["target"]))
        self._render_suggest()
        self._draw_map()

    def _render_suggest(self):
        for child in self.suggest_box.winfo_children():
            child.destroy()
        if not self.suggest:
            return
        ttk.Label(self.suggest_box, text=t("Number of folders:")).pack(side="left")
        for k in self.suggest["options"]:
            text = t("{k} (suggested)", k=k) if k == self.suggest["chosen"] else str(k)
            ttk.Button(self.suggest_box, text=text, command=lambda k=k: (self.folders_var.set(str(k)), self.analyze())).pack(side="left", padx=2)

    def _selected_files(self):
        return [iid[2:] for iid in self.tree.selection() if iid.startswith("f/")]

    def _selected_folder(self):
        iid = self.tree.focus() or next(iter(self.tree.selection()), "")
        if iid.startswith("f/"):
            iid = self.tree.parent(iid)
        name = iid[2:] if iid.startswith("d/") else None
        return None if name == LEFT else name

    def move(self, files=None, to=None):
        """Move files (default: the selected ones) to folder `to` (default:
        the one picked in "Move to:"; LEFT: leave them where they are)."""
        if not self.plan:
            return
        files = files if files is not None else self._selected_files()
        if not files:
            return self._status(t("Select files in the list first."), error=True)
        if to is None:
            picked = self.move_to.get()
            if not picked:
                return
            to = LEFT if picked == t("(leave where it is)") else picked
        for members in list(self.plan["folders"].values()) + [self.left]:
            members[:] = [f for f in members if f not in files]
        (self.left if to == LEFT else self.plan["folders"][to]).extend(files)
        self.render()

    def rename(self, old=None, new=None):
        """Rename a folder; a name that already exists merges the two."""
        old = old or self._selected_folder()
        if not old:
            return self._status(t("Select a folder first."), error=True)
        if new is None:
            new = simpledialog.askstring(t("Rename folder"), t("Folder name"), initialvalue=old, parent=self)
        new = (new or "").strip()
        if not new or new == old:
            return
        folders = self.plan["folders"]
        merged = folders.get(new, []) + folders[old]
        self.plan["folders"] = {(new if name == old else name): (merged if name == old else files)
                                for name, files in folders.items() if name != new}
        self.render()
        if self.tree.exists("d/" + new):
            self.tree.selection_set("d/" + new)
            self.tree.focus("d/" + new)

    def add_folder(self):
        name = self.new_folder.get().strip()
        if not self.plan or not name or name in self.plan["folders"]:
            return
        self.plan["folders"][name] = []
        self.new_folder.set("")
        self.render()

    def split(self, name=None):
        name = name or self._selected_folder()
        if not name:
            return self._status(t("Select a folder first."), error=True)
        files = list(self.plan["folders"][name])
        if len(files) < 4:  # split_folder needs 4+ files to find subgroups in
            return self._status(t("A folder needs 4 or more files to split."), error=True)
        self._status(t("Splitting {name}…", name=name))
        self._background(lambda: self.analyzer.split_folder(name, files), lambda result: self._split_done(name, result))

    def _split_done(self, name, result):
        children, scores = result
        folders = {}
        for folder, files in self.plan["folders"].items():
            for child, members in (children.items() if folder == name else [(folder, files)]):  # in the parent's place
                folders.setdefault(child, []).extend(members)
        self.plan["folders"] = folders
        self.plan["scores"].update(scores)
        self.render()
        self._status(t("Split {name} into {n} folders.", name=name, n=len(children)))

    def _show_preview(self):
        files = self._selected_files()
        text = ""
        if len(files) == 1 and self.plan:
            file = files[0]
            if file not in self.previews:
                # ponytail: read on the Tk thread; at most READ_CHARS of a file, quick enough.
                content = _read_content(os.path.join(self.plan["source"], file))
                self.previews[file] = (content or "")[:600] or t("(no text: grouped by its name only)")
            text = self.previews[file]
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        self.preview.insert("1.0", text)
        self.preview.configure(state="disabled")
        self._draw_map()

    # --- the map ----------------------------------------------------------

    def _folder_of(self, file):
        return next((name for name, files in self.plan["folders"].items() if file in files), None)

    def _draw_map(self):
        self.map.delete("all")
        if not self.plan or not self.plan["map"]:
            return
        width, height = self.map.winfo_width(), self.map.winfo_height()
        pad, selected = 24, self._selected_folder()
        centres = {}
        for file, x, y in self.plan["map"]:
            folder = self._folder_of(file)
            cx, cy = pad + x * (width - 2 * pad), pad + (1 - y) * (height - 2 * pad)
            centres.setdefault(folder, []).append((cx, cy))
            color = HIGHLIGHT if folder and folder == selected else MUTED_DOT
            dot = self.map.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, outline=color, width=2,
                                       fill="" if folder == MISC_FOLDER else color)
            self.map.tag_bind(dot, "<Button-1>", lambda e, f=folder, n=file: self._pick_on_map(f, n))
        # Each folder's name at the middle of its dots (Misc is scattered by nature).
        # ponytail: labels can overlap on crowded maps; the selected one is drawn last, on top.
        for folder, points in sorted(centres.items(), key=lambda item: item[0] == selected):
            if folder in (None, MISC_FOLDER):
                continue
            cx, cy = sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)
            label = self.map.create_text(cx, cy - 14, text=folder, fill=HIGHLIGHT if folder == selected else "gray25",
                                         font=("TkDefaultFont", 9, "bold" if folder == selected else "normal"))
            left, _, right, _ = self.map.bbox(label)
            self.map.move(label, max(0, 4 - left) - max(0, right - width + 4), 0)  # keep it inside the map

    def _pick_on_map(self, folder, file):
        iid = "d/" + (folder or LEFT)
        if self.tree.exists(iid):
            self.tree.selection_set(iid)
            self.tree.focus(iid)
            self.tree.see(iid)
        self._status(f"{file} → {folder or t('(leave where it is)')}")

    # --- apply, history, undo ---------------------------------------------

    def apply(self):
        if not self.plan or self.busy:
            return
        folders = {name: files for name, files in self.plan["folders"].items() if files}
        try:
            validate_folders(folders, self.plan["source"])
        except ValueError as e:
            return messagebox.showerror(t("Apply"), str(e), parent=self)
        copy = self.copy_var.get()
        question = "Copy {n} files into {f} folders in {dir}?" if copy else "Move {n} files into {f} folders in {dir}?"
        count = sum(len(files) for files in folders.values())
        if not messagebox.askyesno(t("Apply"), t(question, n=count, f=len(folders), dir=self.plan["target"]), parent=self):
            return
        try:
            manifest = organize_files(folders, self.plan["source"], self.plan["target"], copy=copy)
        except Exception as e:
            return messagebox.showerror(t("Apply"), str(e), parent=self)
        self.apply_button.state(["disabled"])  # the plan describes files that have moved; analyze again
        self.plan = None
        self._status(t("Done. You can undo it from History.") if manifest else t("Nothing was moved."))

    def show_history(self):
        window = tk.Toplevel(self)
        window.title(t("History"))
        window.geometry("760x320")
        frame = ttk.Frame(window, padding=8)
        frame.pack(fill="both", expand=True)
        table = ttk.Treeview(frame, columns=("when", "files", "where"), show="headings", selectmode="browse")
        for column, heading, width in (("when", t("When"), 150), ("files", t("Files"), 140), ("where", t("Where"), 420)):
            table.heading(column, text=heading)
            table.column(column, width=width)
        table.pack(fill="both", expand=True)

        def load():
            table.delete(*table.get_children())
            for entry in read_history():
                manifest = entry.get("manifest", "")
                state = t("undone") if not os.path.exists(manifest) else (t("copied") if entry.get("copy") else t("moved"))
                where = entry.get("source_dir", "")
                if entry.get("target_dir") not in (None, where):
                    where += f" → {entry['target_dir']}"
                table.insert("", "end", iid=manifest, values=(entry.get("time", ""), f"{entry.get('files', '')} · {state}", where))

        def undo():
            manifest = table.focus()
            # Only manifests this tool recorded (the table lists nothing else), and not twice.
            if not manifest or not os.path.exists(manifest):
                return
            if not messagebox.askyesno(t("Undo"), t("Put these files back where they were?"), parent=window):
                return
            undo_organize(manifest)
            self._status(t("Undone.") if not os.path.exists(manifest) else t("Partly undone: some files were skipped (see the log)."))
            load()

        ttk.Button(frame, text=t("Undo"), command=undo).pack(anchor="e", pady=(8, 0))
        load()
        return window, table, undo


def run(analyzer, path=None, into=None, target_dir=None, copy=False, folders=None):
    App(analyzer, path=path, into=into, target_dir=target_dir, copy=copy, folders=folders).mainloop()
