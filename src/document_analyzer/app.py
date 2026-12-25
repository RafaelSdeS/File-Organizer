"""--ui: the same pipeline in a native window (tkinter, part of Python).

Nothing is served and nothing listens on a port: the window calls the
analyzer directly. The analysis runs in a worker thread (Tk isn't
thread-safe), which hands its result back through a queue the window polls.
The look is our own - ttk's clam theme, recoloured, light or dark - so it is
the same on Windows, macOS and Linux.
"""
import configparser
import locale
import logging
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from statistics import fmean, pstdev
from tkinter import filedialog, messagebox, simpledialog, ttk

from .analyzer import MISC_FOLDER
from .organize import HISTORY_PATH, organize_files, read_history, read_manifest, undo_organize
from .plan import parse_folders, validate_folders

logger = logging.getLogger(__name__)

# The theme last picked with the button; --theme and the config file win over it.
THEME_PATH = os.path.join(os.path.dirname(HISTORY_PATH), "theme")

# The files the user chose to leave where they are. A control character nobody
# types, so never a real folder name (not NUL: Tk cuts strings there).
LEFT = "\x01left"

# Colours from the dataviz reference palette: its blue ramp, the status amber
# (worth a look) and red (personal data), and neutral inks. Each theme is
# stepped for its own surface, not inverted.
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
         "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
PALETTES = {
    "light": {
        "bg": "#f3f4f6", "surface": "#ffffff", "border": "#dcdfe4", "text": "#191919", "muted": "#666666",
        "accent": "#2370cd", "accent_hover": "#1b64be", "accent_text": "#ffffff", "link": "#1b64be",
        "mark": "#257de0", "folder_bg": "#edf4fd", "select": "#cce3fd", "select_text": "#191919",
        "weak": "#fbb315", "weak_bg": "#fff3d1", "danger": "#dc3c3d", "neutral": "#c2c2c2",
        "ramp": BLUES[2:10],  # from the weakest fit to the best: light to dark
    },
    "dark": {
        "bg": "#141414", "surface": "#1f1f1f", "border": "#383838", "text": "#efefef", "muted": "#9c9c9c",
        "accent": "#2370cd", "accent_hover": "#257de0", "accent_text": "#ffffff", "link": "#6aabf1",
        "mark": "#338ced", "folder_bg": "#1c2735", "select": "#1b64be", "select_text": "#ffffff",
        "weak": "#fbb315", "weak_bg": "#3d3114", "danger": "#dc3c3d", "neutral": "#474747",
        "ramp": BLUES[11:3:-1],  # on a dark surface the weak end recedes into it
    },
}

# The window speaks Portuguese to a Portuguese system. Messages from the
# pipeline (errors, progress) stay in English.
PT = {
    "File Organizer": "Organizador de Arquivos",
    "100% local": "100% local",
    "Choose": "Escolher",
    "Review": "Revisar",
    "Apply": "Aplicar",
    "Dark": "Escuro",
    "Light": "Claro",
    "Folder": "Pasta",
    "Choose…": "Escolher…",
    "Analyze": "Analisar",
    "Options ▸": "Opções ▸",
    "Options ▾": "Opções ▾",
    "Into existing folders": "Em pastas que já existem",
    "Number or names of folders": "Número ou nomes das pastas",
    "Empty: picks the number · 5 · Finances, Recipes": "Vazio: escolhe o número · 5 · Finanças, Receitas",
    "Organize a folder by what its files are about": "Organize uma pasta pelo assunto dos arquivos",
    "Everything runs on this computer: no file leaves it.": "Tudo roda neste computador: nenhum arquivo sai dele.",
    "Choose a folder…": "Escolher pasta…",
    "{n} files → {f} folders": "{n} arquivos → {f} pastas",
    "in {dir}": "em {dir}",
    "Number of folders:": "Número de pastas:",
    "{k} (suggested)": "{k} (sugerido)",
    "Move to": "Mover para",
    "Rename…": "Renomear…",
    "Split": "Dividir",
    "New folder…": "Nova pasta…",
    "Drag files onto a folder · right-click for more": "Arraste para uma pasta · botão direito para mais",
    "Folder / file": "Pasta / arquivo",
    "Fit": "Encaixe",
    "Size": "Tamanho",
    "Bar: how well each file fits its folder. Amber: worth a look.":
        "Barra: o quanto cada arquivo combina com a pasta. Âmbar: vale conferir.",
    "Left where they are": "Ficam onde estão",
    "Misc: didn't fit any folder": "Misc: não combinaram com nenhuma pasta",
    "Leave where it is": "Deixar onde está",
    "Open file": "Abrir arquivo",
    "Rename folder…": "Renomear pasta…",
    "Split folder": "Dividir pasta",
    "New folder": "Nova pasta",
    "Folder name": "Nome da pasta",
    "Rename folder": "Renomear pasta",
    "in {folder}": "em {folder}",
    "fit {score}": "encaixe {score}",
    "Looks like it has a {kinds} number: check where it goes.": "Parece ter um número de {kinds}: confira para onde vai.",
    "CARD": "CARTÃO",
    "{n} files selected": "{n} arquivos selecionados",
    "Drag them onto a folder, or use Move to.": "Arraste-os para uma pasta, ou use Mover para.",
    "{n} files · {size}": "{n} arquivos · {size}",
    "Double-click the name to rename it.": "Clique duas vezes no nome para renomeá-la.",
    "Select a file to see the start of its text.": "Selecione um arquivo para ver o começo do texto.",
    "(no text: grouped by its name only)": "(sem texto: agrupado só pelo nome)",
    "Blocks": "Blocos",
    "Similarity": "Semelhança",
    "Blocks: files, by size. {shade} blue: fits better. Amber: worth a look. Red edge: personal data.":
        "Blocos: arquivos, por tamanho. Azul {shade}: combina mais. Âmbar: conferir. Borda vermelha: CPF ou cartão.",
    "Darker": "mais escuro",
    "Brighter": "mais claro",
    "Each dot is a file, placed by content similarity. Hollow dots are in Misc.":
        "Cada ponto é um arquivo, posto pela semelhança de conteúdo. Pontos vazados estão em Misc.",
    "History…": "Histórico…",
    "History": "Histórico",
    "Copy instead of move": "Copiar em vez de mover",
    "Move {n} files": "Mover {n} arquivos",
    "Copy {n} files": "Copiar {n} arquivos",
    "Choose a folder to organize.": "Escolha uma pasta para organizar.",
    "Analyzing… the first run on a big folder can take a few minutes.":
        "Analisando… a primeira vez numa pasta grande pode levar alguns minutos.",
    "Analyzing…": "Analisando…",
    "Doubtful files come first in each folder.": "Os arquivos duvidosos vêm primeiro em cada pasta.",
    "Select files in the list first.": "Selecione arquivos na lista primeiro.",
    "Select a folder first.": "Selecione uma pasta primeiro.",
    "A folder needs 4 or more files to split.": "Uma pasta precisa de 4 ou mais arquivos para ser dividida.",
    "Splitting {name}…": "Dividindo {name}…",
    "Split {name} into {n} folders.": "{name} dividida em {n} pastas.",
    "Copy {n} files into {f} folders in {dir}?": "Copiar {n} arquivos para {f} pastas em {dir}?",
    "Move {n} files into {f} folders in {dir}?": "Mover {n} arquivos para {f} pastas em {dir}?",
    "Done. You can undo it from History.": "Pronto. Dá para desfazer pelo Histórico.",
    "Done: {moved} of {n} files. The rest were left where they were. You can undo it from History.":
        "Pronto: {moved} de {n} arquivos. Os outros ficaram onde estavam. Dá para desfazer pelo Histórico.",
    "Nothing was moved.": "Nada foi movido.",
    "Moving files…": "Movendo arquivos…",
    "Copying files…": "Copiando arquivos…",
    "Undoing…": "Desfazendo…",
    "When": "Quando",
    "Files": "Arquivos",
    "Where": "Onde",
    "copied": "copiados",
    "moved": "movidos",
    "undone": "desfeito",
    "Undo": "Desfazer",
    "No runs yet.": "Nenhuma execução ainda.",
    "Put these files back where they were?": "Devolver estes arquivos para onde estavam?",
    "Undone.": "Desfeito.",
    "Partly undone: {k} of {n} files were skipped, as they were moved or changed since.":
        "Desfeito em parte: {k} de {n} arquivos foram pulados, pois foram movidos ou alterados depois.",
}


def _portuguese():
    for var in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        if os.environ.get(var):
            return os.environ[var].lower().startswith("pt")
    return (locale.getlocale()[0] or "").lower().startswith(("pt", "portuguese"))  # Windows: "Portuguese_Brazil"


PORTUGUESE = _portuguese()


def t(text, **values):
    return ((PT.get(text) if PORTUGUESE else None) or text).format(**values)


def _num(value):
    """0.51, or 0,51 in Portuguese; "" for no value."""
    if value is None:
        return ""
    text = f"{value:.2f}"
    return text.replace(".", ",") if PORTUGUESE else text


def _size(n):
    """Bytes as people read them: 812 B, 2.9 KB, 140 MB."""
    if n is None:
        return ""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            break
        n /= 1024
    text = f"{n:.0f} {unit}" if unit == "B" or n >= 100 else f"{n:.1f} {unit}"
    return text.replace(".", ",") if PORTUGUESE else text


def _disk_size(path):
    """Bytes of a file, or of everything under a folder (a subfolder is one document)."""
    try:
        if not os.path.isdir(path):
            return os.path.getsize(path)
        return sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(path) for name in names)
    except OSError:  # gone, or unreadable: it still gets a (tiny) block
        return 0


def _squarify(sizes, x, y, width, height):
    """[(x, y, w, h)] for each size, in order, tiling the box with cells as
    square as they can be (Bruls, Huizing & van Wijk's squarified treemap).
    Sizes sorted largest first give the squarest cells."""
    if not sizes:
        return []
    sizes = [max(s, 1e-9) for s in sizes]
    total = sum(sizes)
    areas = [s * width * height / total for s in sizes]
    rects, row = [], []

    def worst(row, side):
        s = sum(row)
        return max(max(side * side * a / (s * s), s * s / (side * side * a)) for a in row)

    def place(row):
        nonlocal x, y, width, height
        s = sum(row)
        if width >= height:  # a column down the left side
            column = s / height if height else 0
            top = y
            for a in row:
                h = a / column if column else 0
                rects.append((x, top, column, h))
                top += h
            x, width = x + column, width - column
        else:  # a row along the top
            band = s / width if width else 0
            left = x
            for a in row:
                w = a / band if band else 0
                rects.append((left, y, w, band))
                left += w
            y, height = y + band, height - band

    for a in areas:
        side = min(width, height) or 1e-9
        if row and worst(row + [a], side) > worst(row, side):
            place(row)
            row = []
        row.append(a)
    place(row)
    return rects


def _system_dark():
    """Whether the desktop is in dark mode. Any doubt means light."""
    try:
        if sys.platform == "win32":
            import winreg
            key = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
                return winreg.QueryValueEx(handle, "AppsUseLightTheme")[0] == 0
        if sys.platform == "darwin":
            command = ["defaults", "read", "-g", "AppleInterfaceStyle"]
            return "dark" in subprocess.run(command, capture_output=True, text=True, timeout=2).stdout.lower()
        if "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper():
            # The window colour, not the scheme's name: dark schemes without
            # "dark" in it (Nordic, Sweet) count too. Only on KDE, since other
            # desktops can keep a stale kdeglobals around.
            kde = configparser.ConfigParser(interpolation=None, strict=False)
            kde.read(os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "kdeglobals"),
                     encoding="utf-8")
            r, g, b = (int(v) for v in kde["Colors:Window"]["BackgroundNormal"].split(",")[:3])
            return 0.299 * r + 0.587 * g + 0.114 * b < 128
        # ponytail: GNOME's setting (and GTK theme names); other desktops use --theme dark.
        for key in ("color-scheme", "gtk-theme"):
            command = ["gsettings", "get", "org.gnome.desktop.interface", key]
            if "dark" in subprocess.run(command, capture_output=True, text=True, timeout=2).stdout.lower():
                return True
    except Exception:
        pass
    return False


def _title_bar(window, dark):
    """A dark title bar where the system takes the hint (best effort)."""
    try:
        if sys.platform == "win32":
            import ctypes
            window.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
            value = ctypes.c_int(1 if dark else 0)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(value), ctypes.sizeof(value))
        elif window.tk.call("tk", "windowingsystem") == "aqua":
            window.tk.call("::tk::unsupported::MacWindowStyle", "appearance", window, "darkaqua" if dark else "aqua")
    except Exception:  # an older Windows or Tk: the default title bar
        pass


def _folder_icon(master, size):
    """The app's icon, drawn on a 32x32 grid: a blue folder holding the map's
    blocks, one of them amber. docs/logo.svg has the same boxes, and
    docs/icon.png is this at 1024: change them together."""
    image = tk.PhotoImage(master=master, width=size, height=size)

    def box(color, *corners):
        image.put(color, to=tuple(round(c * size / 32) for c in corners))
    box(BLUES[10], 2, 4, 14, 8)   # tab
    box(BLUES[10], 2, 7, 30, 28)  # back
    if size < 32:  # the gaps between blocks would vanish: a plain front
        box(BLUES[7], 2, 11, 30, 28)
        return image
    box(BLUES[2], 3, 11, 12, 20)
    box(BLUES[5], 3, 21, 12, 27)
    box(BLUES[6], 13, 11, 22, 17)
    box(BLUES[0], 13, 18, 22, 27)
    box(BLUES[4], 23, 11, 29, 20)
    box(PALETTES["light"]["weak"], 23, 21, 29, 27)
    return image


def _fonts(root):
    base = tkfont.nametofont("TkDefaultFont", root=root)
    family, size = base.actual("family"), base.actual("size")

    def font(step, weight="normal"):  # Tk sizes are points when positive, pixels when negative
        return tkfont.Font(root, family=family, size=size + step if size > 0 else size - round(step * 4 / 3), weight=weight)
    return {"body": base, "bold": font(0, "bold"), "small": font(-1), "small_bold": font(-1, "bold"),
            "h2": font(2, "bold"), "title": font(4, "bold")}


def _fit(text, font, width):
    """text, cut with … to fit width pixels."""
    if font.measure(text) <= width:
        return text
    while text and font.measure(text + "…") > width:
        text = text[:-1]
    return text + "…" if text else ""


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
    def __init__(self, analyzer, path=None, into=None, target_dir=None, copy=False, folders=None, theme="auto"):
        if sys.platform == "win32":
            try:  # sharp text on HiDPI screens instead of a blurry upscale
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        super().__init__(className="file-organizer")  # WM_CLASS, matched by the .desktop file
        self.analyzer, self.target_dir = analyzer, target_dir
        self.plan = None  # the last analysis: folders, scores, sizes, sensitive, contents, map, source, target, suggest
        self.left, self.previews, self.suggest = [], {}, None
        self.jobs, self.busy = queue.Queue(), False
        self.drag, self.hovered, self.map_items, self.images, self.popup = None, None, {}, {}, None
        self.progress = _Progress()
        package = logging.getLogger(__package__)
        package.addHandler(self.progress)
        if not package.isEnabledFor(logging.INFO):  # --quiet: the status line still needs the progress
            package.setLevel(logging.INFO)

        self.title(t("File Organizer"))
        self.geometry("1100x760")
        self.minsize(860, 640)
        self.style = ttk.Style(self)
        self.fonts = _fonts(self)
        self.path_var = tk.StringVar(value=path or "")
        self.into_var = tk.StringVar(value=into or "")
        self.folders_var = tk.StringVar(value=", ".join(folders) if isinstance(folders, list) else str(folders or ""))
        self.copy_var = tk.BooleanVar(value=copy)
        self.copy_var.trace_add("write", lambda *_: self._update_apply())
        self.status_var, self.k_var, self.map_mode = tk.StringVar(), tk.IntVar(), tk.StringVar(value="blocks")
        self._build()
        if theme not in PALETTES:  # no --theme: the one last picked with the button
            try:
                with open(THEME_PATH, encoding="utf-8") as f:
                    theme = f.read().strip()
            except OSError:
                pass
        if theme not in PALETTES:
            theme = "dark" if _system_dark() else "light"
        self._apply_theme(theme)
        self.window_icons = (_folder_icon(self, 64), _folder_icon(self, 32))
        self.iconphoto(True, *self.window_icons)
        self._step(0)
        self.after(100, self._poll)
        if path:
            self.analyze()

    # --- layout ---------------------------------------------------------

    def _build(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = ttk.Frame(self, padding=(16, 12, 16, 4))
        header.grid(row=0, column=0, sticky="ew")
        self.logo = ttk.Label(header)
        self.logo.pack(side="left")
        ttk.Label(header, text=t("File Organizer"), style="Title.TLabel").pack(side="left", padx=(8, 8))
        ttk.Label(header, text=t("100% local"), style="Muted.TLabel").pack(side="left", pady=(4, 0))
        self.theme_button = ttk.Button(header, style="Link.TButton", command=self.toggle_theme)
        self.theme_button.pack(side="right")
        steps = ttk.Frame(header)
        steps.pack(side="right", padx=24)
        self.steps = []
        for i, name in enumerate((t("Choose"), t("Review"), t("Apply"))):
            if i:
                ttk.Label(steps, text="›", style="Step.TLabel").pack(side="left", padx=8)
            self.steps.append(ttk.Label(steps, text=f"{i + 1}  {name}", style="Step.TLabel"))
            self.steps[-1].pack(side="left")

        form = ttk.Frame(self, padding=(16, 8, 16, 8))
        form.grid(row=1, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text=t("Folder")).grid(row=0, column=0, sticky="w", padx=(0, 10))
        entry = ttk.Entry(form, textvariable=self.path_var)
        entry.grid(row=0, column=1, sticky="ew")
        entry.bind("<Return>", lambda e: self.analyze())
        ttk.Button(form, text=t("Choose…"), command=lambda: self._choose(self.path_var, analyze=True)).grid(row=0, column=2, padx=(8, 0))
        self.analyze_button = ttk.Button(form, text=t("Analyze"), command=self.analyze)
        self.analyze_button.grid(row=0, column=3, padx=(8, 0))
        self.options_button = ttk.Button(form, style="Link.TButton", command=self._toggle_options)
        self.options_button.grid(row=0, column=4, padx=(12, 0))
        self.options = ttk.Frame(form)
        self.options.grid(row=1, column=0, columnspan=5, sticky="ew", pady=(6, 0))
        self.options.columnconfigure(1, weight=1)
        ttk.Label(self.options, text=t("Into existing folders")).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(self.options, textvariable=self.into_var).grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Button(self.options, text=t("Choose…"), command=lambda: self._choose(self.into_var)).grid(row=0, column=2, padx=(8, 0))
        ttk.Label(self.options, text=t("Number or names of folders")).grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        row = ttk.Frame(self.options)
        row.grid(row=1, column=1, columnspan=2, sticky="ew")
        folders = ttk.Entry(row, textvariable=self.folders_var, width=26)
        folders.pack(side="left")
        folders.bind("<Return>", lambda e: self.analyze())
        ttk.Label(row, text=t("Empty: picks the number · 5 · Finances, Recipes"), style="Muted.TLabel").pack(side="left", padx=10)
        self.options_open = not (self.into_var.get() or self.folders_var.get())  # flipped right below
        self._toggle_options()

        body = ttk.Frame(self, padding=(16, 4, 16, 0))
        body.grid(row=2, column=0, sticky="nsew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.results = self._build_results(body)
        self.results.grid(row=0, column=0, sticky="nsew")
        self.welcome = self._build_welcome(body)
        self.welcome.grid(row=0, column=0, sticky="nsew")  # on top until there's a result

        footer = ttk.Frame(self, padding=(16, 10, 16, 14))
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(footer, textvariable=self.status_var, style="Muted.TLabel", anchor="w")
        self.status_label.grid(row=0, column=0, sticky="ew")
        self.bar = ttk.Progressbar(footer, mode="indeterminate", length=140)
        self.bar.grid(row=0, column=1, padx=12)
        self.bar.grid_remove()  # shown while working
        ttk.Button(footer, text=t("History…"), command=self.show_history).grid(row=0, column=2)
        ttk.Checkbutton(footer, text=t("Copy instead of move"), variable=self.copy_var).grid(row=0, column=3, padx=16)
        self.apply_button = ttk.Button(footer, text=t("Apply"), style="Accent.TButton", command=self.apply, state="disabled")
        self.apply_button.grid(row=0, column=4)

    def _build_welcome(self, body):
        frame = ttk.Frame(body)
        card = ttk.Frame(frame, style="Card.TFrame", padding=(48, 36))
        card.place(relx=0.5, rely=0.42, anchor="center")
        self.welcome_icon = ttk.Label(card, style="Card.TLabel")
        self.welcome_icon.pack()
        ttk.Label(card, text=t("Organize a folder by what its files are about"), style="CardTitle.TLabel").pack(pady=(14, 4))
        ttk.Label(card, text=t("Everything runs on this computer: no file leaves it."), style="CardMuted.TLabel").pack()
        self.welcome_button = ttk.Button(card, text=t("Choose a folder…"), style="Accent.TButton",
                                         command=lambda: self._choose(self.path_var, analyze=True))
        self.welcome_button.pack(pady=(20, 0))
        return frame

    def _build_results(self, body):
        frame = ttk.Frame(body)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(2, weight=1)

        head = ttk.Frame(frame)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.summary = ttk.Label(head, style="H2.TLabel")
        self.summary.pack(side="left")
        self.where = ttk.Label(head, style="Muted.TLabel")
        self.where.pack(side="left", padx=10, pady=(3, 0))
        self.suggest_box = ttk.Frame(head)
        self.suggest_box.pack(side="right")

        tools = ttk.Frame(frame)
        tools.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.move_button = ttk.Menubutton(tools, text=t("Move to"))
        self.move_button.pack(side="left")
        ttk.Button(tools, text=t("Rename…"), command=self.rename).pack(side="left", padx=(6, 0))
        self.split_button = ttk.Button(tools, text=t("Split"), command=self.split)
        self.split_button.pack(side="left", padx=(6, 0))
        ttk.Button(tools, text=t("New folder…"), command=self.add_folder).pack(side="left", padx=(6, 0))
        ttk.Label(tools, text=t("Drag files onto a folder · right-click for more"), style="Muted.TLabel").pack(side="left", padx=14)

        vertical = ttk.PanedWindow(frame, orient="vertical")
        vertical.grid(row=2, column=0, sticky="nsew")
        horizontal = ttk.PanedWindow(vertical, orient="horizontal")
        vertical.add(horizontal, weight=3)

        tree_box = ttk.Frame(horizontal)
        tree_box.rowconfigure(0, weight=1)
        tree_box.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(tree_box, columns=("score", "size"), selectmode="extended", height=8)
        for column, heading, width, anchor in (("#0", t("Folder / file"), 220, "w"), ("score", t("Fit"), 56, "e"),
                                               ("size", t("Size"), 76, "e")):
            width = max(width, self.fonts["bold"].measure(heading) + 28)  # the heading fits, in any language
            self.tree.heading(column, text=heading, anchor=anchor)
            self.tree.column(column, width=width, minwidth=width if column != "#0" else 120, anchor=anchor,
                             stretch=column == "#0")  # the name column takes the rest
        scroll = ttk.Scrollbar(tree_box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        ttk.Label(tree_box, text=t("Bar: how well each file fits its folder. Amber: worth a look."),
                  style="Muted.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._show_details())
        self.tree.bind("<Double-1>", self._double_click)
        self.tree.bind("<F2>", lambda e: self.rename())
        self.tree.bind("<ButtonPress-1>", self._press)
        self.tree.bind("<B1-Motion>", self._drag_motion)
        self.tree.bind("<ButtonRelease-1>", self._release)
        clicks = ("<Button-2>", "<Control-Button-1>") if self.tk.call("tk", "windowingsystem") == "aqua" else ("<Button-3>",)
        for sequence in clicks + ("<Shift-F10>", "<Menu>", "<App>"):
            try:
                self.tree.bind(sequence, self._popup)
            except tk.TclError:  # a key this windowing system doesn't have
                pass
        horizontal.add(tree_box, weight=3)

        details = ttk.Frame(horizontal, style="Card.TFrame", padding=1)
        self.details = tk.Text(details, wrap="word", width=36, height=10, relief="flat", borderwidth=0,
                               highlightthickness=0, padx=14, pady=12, cursor="arrow", state="disabled")
        self.open_button = ttk.Button(details, text=t("Open file"), command=self.open_file)
        self.open_button.pack(side="bottom", anchor="e", padx=12, pady=12)
        self.details.pack(fill="both", expand=True)
        horizontal.add(details, weight=2)

        map_box = ttk.Frame(vertical, padding=(0, 10, 0, 0))
        map_head = ttk.Frame(map_box)
        map_head.pack(fill="x")
        for value, text in (("blocks", t("Blocks")), ("dots", t("Similarity"))):
            ttk.Radiobutton(map_head, text=text, value=value, variable=self.map_mode, style="Toolbutton",
                            command=self._draw_map).pack(side="left", padx=(0, 2))
        self.map_legend = ttk.Label(map_head, style="Muted.TLabel")
        self.map_legend.pack(side="left", padx=12)
        self.map = tk.Canvas(map_box, height=240, highlightthickness=0, borderwidth=0)
        self.map.pack(fill="both", expand=True, pady=(8, 0))
        self.map.bind("<Configure>", lambda e: self._draw_map())
        self.map.bind("<Motion>", self._map_motion)
        self.map.bind("<Leave>", lambda e: self._map_hover(None, e))
        self.map.bind("<Button-1>", self._map_click)
        vertical.add(map_box, weight=2)
        return frame

    def _apply_theme(self, name):
        self.theme, c, f = name, PALETTES[name], self.fonts
        self.colors = c
        s = self.style
        s.theme_use("clam")  # the one built-in theme that takes colours, on every system
        s.configure(".", background=c["bg"], foreground=c["text"], fieldbackground=c["surface"], bordercolor=c["border"],
                    lightcolor=c["bg"], darkcolor=c["bg"], troughcolor=c["bg"], selectbackground=c["select"],
                    selectforeground=c["select_text"], insertcolor=c["text"], focuscolor=c["mark"], arrowcolor=c["text"],
                    font=f["body"])
        s.map(".", foreground=[("disabled", c["muted"])])
        for label, options in (("Muted.TLabel", {"foreground": c["muted"]}), ("Error.TLabel", {"foreground": c["danger"]}),
                               ("Title.TLabel", {"font": f["title"]}), ("H2.TLabel", {"font": f["h2"]}),
                               ("Step.TLabel", {"foreground": c["muted"]}), ("StepOn.TLabel", {"foreground": c["link"], "font": f["bold"]}),
                               ("Card.TLabel", {"background": c["surface"]}),
                               ("CardTitle.TLabel", {"background": c["surface"], "font": f["h2"]}),
                               ("CardMuted.TLabel", {"background": c["surface"], "foreground": c["muted"]})):
            s.configure(label, **options)
        s.configure("Card.TFrame", background=c["surface"], bordercolor=c["border"], relief="solid", borderwidth=1)

        def button(style, background, foreground, hover, pressed, **extra):
            edges = {"lightcolor": background, "darkcolor": background, "bordercolor": extra.pop("border", c["border"])}
            s.configure(style, background=background, foreground=foreground, **edges, **extra)
            states = [("disabled", c["bg"] if background != c["accent"] else c["border"]), ("pressed", pressed), ("active", hover)]
            s.map(style, background=states, lightcolor=states, darkcolor=states,
                  foreground=[("disabled", c["muted"])])
        button("TButton", c["surface"], c["text"], c["folder_bg"], c["select"], padding=(12, 5))
        s.map("TButton", bordercolor=[("focus", c["mark"])])
        button("Accent.TButton", c["accent"], c["accent_text"], c["accent_hover"], c["accent_hover"],
               border=c["accent"], padding=(14, 5), font=f["bold"])
        button("Link.TButton", c["bg"], c["link"], c["bg"], c["bg"], border=c["bg"], padding=(2, 2))
        s.map("Link.TButton", foreground=[("active", c["text"])], bordercolor=[("focus", c["bg"])])
        button("TMenubutton", c["surface"], c["text"], c["folder_bg"], c["select"], padding=(12, 5), arrowcolor=c["text"])
        s.configure("Toolbutton", background=c["surface"], foreground=c["text"], padding=(10, 4), anchor="center",
                    lightcolor=c["surface"], darkcolor=c["surface"], bordercolor=c["border"])
        selected = [("selected", c["accent"]), ("active", c["folder_bg"])]
        s.map("Toolbutton", background=selected, lightcolor=selected, darkcolor=selected,
              bordercolor=[("selected", c["accent"])], foreground=[("selected", c["accent_text"])])
        s.configure("TEntry", fieldbackground=c["surface"], foreground=c["text"], padding=(8, 5), insertcolor=c["text"],
                    lightcolor=c["surface"], darkcolor=c["surface"], bordercolor=c["border"])
        s.map("TEntry", bordercolor=[("focus", c["mark"])], lightcolor=[("focus", c["mark"])])
        s.configure("TCheckbutton", indicatorbackground=c["surface"], indicatorforeground=c["accent_text"],
                    upperbordercolor=c["border"], lowerbordercolor=c["border"])
        s.map("TCheckbutton", indicatorbackground=[("selected", c["accent"]), ("pressed", c["select"])],
              background=[("active", c["bg"])])
        s.configure("Treeview", background=c["surface"], fieldbackground=c["surface"], foreground=c["text"],
                    rowheight=f["body"].metrics("linespace") + 10, bordercolor=c["border"],
                    lightcolor=c["surface"], darkcolor=c["surface"])
        s.map("Treeview", background=[("selected", c["select"])], foreground=[("selected", c["select_text"])])
        s.configure("Treeview.Heading", background=c["bg"], foreground=c["muted"], font=f["bold"], relief="flat",
                    padding=(8, 5), bordercolor=c["border"], lightcolor=c["bg"], darkcolor=c["bg"])
        s.map("Treeview.Heading", background=[("active", c["folder_bg"])])
        s.configure("Vertical.TScrollbar", background=c["border"], troughcolor=c["surface"], bordercolor=c["surface"],
                    lightcolor=c["border"], darkcolor=c["border"], arrowcolor=c["muted"], gripcount=0)
        s.map("Vertical.TScrollbar", background=[("active", c["muted"])])
        s.configure("Horizontal.TProgressbar", background=c["mark"], troughcolor=c["border"], bordercolor=c["border"],
                    lightcolor=c["mark"], darkcolor=c["mark"])
        s.configure("Sash", sashthickness=8, gripcount=0)

        # The plain tk widgets: ours, and the ones dialogs create later (option database).
        for cls, background, foreground in (("Toplevel", c["bg"], None), ("Frame", c["bg"], None), ("Label", c["bg"], c["text"]),
                                            ("Message", c["bg"], c["text"]), ("Button", c["surface"], c["text"]),
                                            ("Entry", c["surface"], c["text"]), ("Listbox", c["surface"], c["text"])):
            self.option_add(f"*{cls}.background", background)
            if foreground:
                self.option_add(f"*{cls}.foreground", foreground)
        self.option_add("*Entry.insertBackground", c["text"])
        self.option_add("*selectBackground", c["select"])
        self.option_add("*selectForeground", c["select_text"])
        self.configure(background=c["bg"])
        self.map.configure(background=c["surface"])
        self.details.configure(background=c["surface"], foreground=c["text"], selectbackground=c["select"],
                               selectforeground=c["select_text"], insertbackground=c["text"], font=f["body"])
        self.details.tag_configure("title", font=f["h2"], spacing3=4)
        self.details.tag_configure("meta", foreground=c["muted"])
        self.details.tag_configure("warn", foreground=c["danger"], font=f["bold"], spacing1=8)
        self.details.tag_configure("body", foreground=c["text"])
        self.tree.tag_configure("folder", background=c["folder_bg"], font=f["bold"])
        self.tree.tag_configure("weak", background=c["weak_bg"])
        self.tree.tag_configure("drop", background=c["select"])  # configured last: wins over "folder"

        self.images.clear()
        self.logo.configure(image=self._image("logo"))
        self.welcome_icon.configure(image=self._image("welcome"))
        self.theme_button.configure(text=f"☀  {t('Light')}" if name == "dark" else f"☾  {t('Dark')}")
        _title_bar(self, name == "dark")
        if self.plan:
            self.render()

    def toggle_theme(self):
        self._apply_theme("light" if self.theme == "dark" else "dark")
        try:
            os.makedirs(os.path.dirname(THEME_PATH), exist_ok=True)
            with open(THEME_PATH, "w", encoding="utf-8") as f:
                f.write(self.theme)
        except OSError as e:
            logger.warning(f"Could not remember the theme in {THEME_PATH}: {e}")

    def _image(self, kind, score=None, weak=False):
        """Drawn images, cached until the theme changes."""
        if kind == "bar" and score is None:
            return ""
        key = (kind, None if score is None else round(min(max(score, 0), 1) * 10), weak)
        if key not in self.images:
            line = self.fonts["body"].metrics("linespace")
            if kind == "bar":  # how well a file fits its folder, in tenths
                width, height = 36, line
                image = tk.PhotoImage(master=self, width=width + 8, height=height)  # unset pixels are transparent
                top, bottom = height // 2 - 3, height // 2 + 3
                image.put(self.colors["border"], to=(0, top, width, bottom))
                image.put(self.colors["weak" if weak else "mark"], to=(0, top, max(1, round(width * key[1] / 10)), bottom))
            else:
                image = _folder_icon(self, {"folder": line, "logo": 32, "welcome": 64}[kind])
            self.images[key] = image
        return self.images[key]

    def _step(self, current):
        for i, label in enumerate(self.steps):
            label.configure(style="StepOn.TLabel" if i == current else "Step.TLabel")

    def _toggle_options(self):
        self.options_open = not self.options_open
        if self.options_open:
            self.options.grid()
        else:
            self.options.grid_remove()
        self.options_button.configure(text=t("Options ▾") if self.options_open else t("Options ▸"))

    def destroy(self):
        logging.getLogger(__package__).removeHandler(self.progress)
        super().destroy()

    def _choose(self, var, analyze=False):
        folder = filedialog.askdirectory(parent=self, initialdir=os.path.expanduser(var.get() or "~"))
        if folder:
            var.set(folder)
            if analyze:
                self.analyze()

    def _status(self, text, error=False):
        self.status_var.set(text)
        self.status_label.configure(style="Error.TLabel" if error else "Muted.TLabel")

    # --- background work --------------------------------------------------

    def _buttons(self):
        return self.analyze_button, self.apply_button, self.split_button, self.welcome_button

    def _background(self, work, done, label="Analyzing…", daemon=True):
        """Run work() in a thread; done(result) runs back on the Tk thread.
        daemon=False for work that must not be cut off when the window
        closes (moving files): Python then waits for it before exiting."""
        self.busy, self.busy_label = True, label
        self.progress.message = ""
        self.bar.grid()
        self.bar.start(12)
        for button in self._buttons():
            button.state(["disabled"])

        def run():
            try:
                self.jobs.put((done, work(), None))
            except Exception as e:  # shown in the window; the app keeps running
                self.jobs.put((done, None, e))
        threading.Thread(target=run, daemon=daemon).start()

    def _poll(self):
        if self.busy and self.progress.message:
            self._status(f"{t(self.busy_label)} {self.progress.message}")
        try:
            while True:
                done, result, error = self.jobs.get_nowait()
                self.busy = False
                self.bar.stop()
                self.bar.grid_remove()
                for button in self._buttons():
                    if button is not self.apply_button or self.plan:
                        button.state(["!disabled"])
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
        """In the worker thread: the analysis, the map (t-SNE takes a while
        too) and the files' sizes."""
        structure = self.analyzer.analyze_directory(source, into=into, folders=folders)
        last_run = self.analyzer.last_run
        k_scores = last_run["k_scores"]  # None when the user fixed the folders
        return {
            "folders": {name: list(files) for name, files in structure.items()},
            "scores": dict(last_run["scores"]),
            "sizes": {f: _disk_size(os.path.join(source, f)) for files in structure.values() for f in files},
            "sensitive": last_run["sensitive"],
            "contents": dict(zip(last_run["paths"], last_run["contents"])),  # the preview: never read twice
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
        self.results.tkraise()
        self._step(1)
        self.render()
        self._status(t("Doubtful files come first in each folder."))

    # --- the folder list --------------------------------------------------

    def _groups(self):
        return list(self.plan["folders"].items()) + ([(LEFT, self.left)] if self.left else [])

    def _members(self, name):
        return self.left if name == LEFT else self.plan["folders"].get(name, [])

    @staticmethod
    def _label(name):
        return {LEFT: t("Left where they are"), MISC_FOLDER: t("Misc: didn't fit any folder")}.get(name, name)

    def _weak_cutoff(self):
        """Files scoring below mean - 1 std of this run are worth a look."""
        # ponytail: one cutoff for the whole run; per folder if it flags whole folders.
        values = [s for s in self.plan["scores"].values() if s is not None]
        return fmean(values) - pstdev(values) if len(values) >= 3 else float("-inf")

    def render(self):
        selection, focus = self.tree.selection(), self.tree.focus()
        self.tree.delete(*self.tree.get_children())
        plan = self.plan
        scores, sizes, sensitive = plan["scores"], plan["sizes"], plan["sensitive"]
        cutoff = self._weak_cutoff()
        for name, files in self._groups():
            total = sum(sizes.get(f, 0) for f in files)
            self.tree.insert("", "end", iid="d/" + name, text=f" {self._label(name)} · {len(files)}", image=self._image("folder"),
                             values=("", _size(total)), open=True, tags=("folder",))
            for file in sorted(files, key=lambda f: scores.get(f, 1)):
                score = scores.get(file)
                weak = score is not None and score < cutoff
                kinds = ", ".join(t(kind.upper()) for kind in sensitive.get(file, []))
                self.tree.insert("d/" + name, "end", iid="f/" + file, text=f" {file}" + (f"   ⚠ {kinds}" if kinds else ""),
                                 image=self._image("bar", score, weak), values=(_num(score), _size(sizes.get(file))),
                                 tags=("weak",) if weak else ())
        self.tree.selection_set([iid for iid in selection if self.tree.exists(iid)])
        if self.tree.exists(focus):
            self.tree.focus(focus)
        old = self.move_button.cget("menu")
        self.move_button.configure(menu=self._move_menu(self.move_button))
        if old:
            self.nametowidget(str(old)).destroy()
        moved = sum(len(files) for files in plan["folders"].values())
        used = sum(1 for files in plan["folders"].values() if files)
        self.summary.configure(text=t("{n} files → {f} folders", n=moved, f=used))
        self.where.configure(text=t("in {dir}", dir=plan["target"]))
        self._render_suggest()
        self._update_apply()
        self._show_details()  # also redraws the map

    def _render_suggest(self):
        for child in self.suggest_box.winfo_children():
            child.destroy()
        if not self.suggest:
            return
        ttk.Label(self.suggest_box, text=t("Number of folders:"), style="Muted.TLabel").pack(side="left", padx=(0, 8))
        typed = self.folders_var.get().strip()
        self.k_var.set(int(typed) if typed.isdigit() else self.suggest["chosen"])
        for k in self.suggest["options"]:
            text = t("{k} (suggested)", k=k) if k == self.suggest["chosen"] else str(k)
            ttk.Radiobutton(self.suggest_box, text=text, value=k, variable=self.k_var, style="Toolbutton",
                            command=lambda k=k: (self.folders_var.set(str(k)), self.analyze())).pack(side="left", padx=(0, 2))

    def _update_apply(self):
        if not self.plan:
            return self.apply_button.configure(text=t("Apply"))
        n = sum(len(files) for files in self.plan["folders"].values())
        self.apply_button.configure(text=t("Copy {n} files", n=n) if self.copy_var.get() else t("Move {n} files", n=n))

    def _selected_files(self):
        return [iid[2:] for iid in self.tree.selection() if iid.startswith("f/")]

    def _selected_folder(self):
        iid = self.tree.focus() or next(iter(self.tree.selection()), "")
        if iid.startswith("f/"):
            iid = self.tree.parent(iid)
        name = iid[2:] if iid.startswith("d/") else None
        return None if name == LEFT else name

    def _select(self, iid):
        if self.tree.exists(iid):
            self.tree.selection_set(iid)
            self.tree.focus(iid)
            self.tree.see(iid)

    def move(self, files=None, to=None):
        """Move files (default: the selected ones) to folder `to` (LEFT:
        leave them where they are)."""
        if not self.plan or to is None:
            return
        files = files if files is not None else self._selected_files()
        if not files:
            return self._status(t("Select files in the list first."), error=True)
        for members in list(self.plan["folders"].values()) + [self.left]:
            members[:] = [f for f in members if f not in files]
        (self.left if to == LEFT else self.plan["folders"][to]).extend(files)
        self.render()

    def _move_menu(self, master):
        menu = self._menu(master)
        for name in (self.plan["folders"] if self.plan else []):
            menu.add_command(label=name, command=lambda n=name: self.move(to=n))
        menu.add_separator()
        menu.add_command(label=t("Leave where it is"), command=lambda: self.move(to=LEFT))
        return menu

    def _menu(self, master):
        c = self.colors
        return tk.Menu(master, tearoff=0, background=c["surface"], foreground=c["text"], activebackground=c["select"],
                       activeforeground=c["select_text"], borderwidth=1, activeborderwidth=0, relief="solid")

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
        self._select("d/" + new)

    def add_folder(self, name=None):
        if not self.plan:
            return
        if name is None:
            name = simpledialog.askstring(t("New folder"), t("Folder name"), parent=self)
        name = (name or "").strip()
        if not name or name in self.plan["folders"]:
            return
        self.plan["folders"][name] = []
        self.render()
        self._select("d/" + name)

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

    def open_file(self, file=None):
        """Open a file with the system's own app for it."""
        file = file or next(iter(self._selected_files()), None)
        if not file or not self.plan:
            return
        path = os.path.abspath(os.path.join(self.plan["source"], file))
        try:
            if sys.platform == "win32":
                os.startfile(path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            self._status(str(e), error=True)

    # --- mouse: drag files onto folders, right-click menu -------------------

    def _drop_target(self, iid):
        """The folder a drop on row `iid` goes to (LEFT for "left where
        they are"), or None off the folders."""
        if iid.startswith("f/"):
            iid = self.tree.parent(iid)
        return iid[2:] if iid.startswith("d/") else None

    def _press(self, event):
        row = self.tree.identify_row(event.y)
        self.drag = {"row": row, "y": event.y, "moving": False, "kept": False, "target": None}
        # Pressing on a file that's already selected keeps a multi-selection to
        # drag; a plain click on it selects just it, on release.
        if row.startswith("f/") and row in self.tree.selection() and not event.state & 0x000D:  # Shift, Control, Command
            self.drag["kept"] = True
            self.tree.focus_set()
            return "break"

    def _drag_motion(self, event):
        drag = self.drag
        if not drag or not drag["row"].startswith("f/") or not self.plan:
            return
        if not drag["moving"] and abs(event.y - drag["y"]) < 6:
            return
        drag["moving"] = True
        self.tree.configure(cursor="hand2")
        target = self._drop_target(self.tree.identify_row(event.y))
        if target != drag["target"]:
            for name in (drag["target"], target):
                if name is not None and self.tree.exists("d/" + name):
                    self.tree.item("d/" + name, tags=("folder", "drop") if name == target else ("folder",))
            drag["target"] = target
        return "break"

    def _release(self, event):
        drag, self.drag = self.drag, None
        if not drag:
            return
        self.tree.configure(cursor="")
        if drag["moving"]:
            if drag["target"] is not None and self.tree.exists("d/" + drag["target"]):
                self.tree.item("d/" + drag["target"], tags=("folder",))
            files = self._selected_files() if drag["row"] in self.tree.selection() else [drag["row"][2:]]
            to = self._drop_target(self.tree.identify_row(event.y))
            if to is not None:
                self.move(files, to)
        elif drag["kept"]:
            self._select(drag["row"])

    def _double_click(self, event):
        row = self.tree.identify_row(event.y)
        if row.startswith("f/"):
            self.open_file(row[2:])
        elif row.startswith("d/") and row != "d/" + LEFT:
            self.rename(row[2:])
        return "break"

    def _popup(self, event):
        if not self.plan:
            return
        if event.type == tk.EventType.ButtonPress:  # right-click selects what it's on, unless it's already selected
            row = self.tree.identify_row(event.y)
            if row and row not in self.tree.selection():
                self._select(row)
            x, y = event.x_root, event.y_root
        else:  # from the keyboard: under the focused row
            box = self.tree.bbox(self.tree.focus()) if self.tree.focus() else None
            x = self.tree.winfo_rootx() + 24
            y = self.tree.winfo_rooty() + (box[1] + box[3] if box else 24)
        if self.popup:
            self.popup.destroy()
        menu = self.popup = self._menu(self)
        files, folder = self._selected_files(), self._selected_folder()
        if files:
            menu.add_cascade(label=t("Move to"), menu=self._move_menu(menu))
            if len(files) == 1:
                menu.add_command(label=t("Open file"), command=self.open_file)
            menu.add_separator()
        if folder:
            menu.add_command(label=t("Rename folder…"), accelerator="F2", command=self.rename)
            menu.add_command(label=t("Split folder"), command=self.split)
        menu.add_command(label=t("New folder…"), command=self.add_folder)
        try:
            menu.tk_popup(x, y)
        finally:
            menu.grab_release()
        return "break"

    # --- the details pane -------------------------------------------------

    def _write_details(self, *parts):
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        for text, tag in parts:
            self.details.insert("end", text, tag)
        self.details.configure(state="disabled")

    def _preview(self, file):
        if file not in self.previews:
            content = self.plan["contents"].get(file)
            self.previews[file] = (content or "")[:600] or t("(no text: grouped by its name only)")
        return self.previews[file]

    def _show_details(self):
        plan, files, focus = self.plan, self._selected_files(), self.tree.focus()
        self.open_button.state(["!disabled" if plan and len(files) == 1 else "disabled"])
        if not plan:
            self._write_details()
        elif len(files) == 1:
            file = files[0]
            meta = [t("in {folder}", folder=self._label(self._folder_of(file) or LEFT))]
            if plan["scores"].get(file) is not None:
                meta.append(t("fit {score}", score=_num(plan["scores"][file])))
            meta.append(_size(plan["sizes"].get(file)))
            parts = [(file + "\n", "title"), (" · ".join(meta) + "\n", "meta")]
            kinds = plan["sensitive"].get(file)
            if kinds:
                parts.append(("⚠ " + t("Looks like it has a {kinds} number: check where it goes.",
                                        kinds=", ".join(t(k.upper()) for k in kinds)) + "\n", "warn"))
            parts.append(("\n" + self._preview(file), "body"))
            self._write_details(*parts)
        elif files:
            self._write_details((t("{n} files selected", n=len(files)) + "\n", "title"),
                                (t("Drag them onto a folder, or use Move to."), "meta"))
        elif focus.startswith("d/") and focus in self.tree.selection():
            name, members = focus[2:], self._members(focus[2:])
            size = _size(sum(plan["sizes"].get(f, 0) for f in members))
            parts = [(self._label(name) + "\n", "title"), (t("{n} files · {size}", n=len(members), size=size) + "\n", "meta")]
            if name != LEFT:
                parts.append(("\n" + t("Double-click the name to rename it."), "meta"))
            self._write_details(*parts)
        else:
            self._write_details((t("Select a file to see the start of its text."), "meta"))
        self._draw_map()

    # --- the map: blocks (treemap) or dots (similarity) --------------------

    def _folder_of(self, file):
        return next((name for name, files in self.plan["folders"].items() if file in files), None)

    def _draw_map(self):
        self.map.delete("all")
        self.map_items, self.hovered = {}, None
        blocks = self.map_mode.get() == "blocks"
        self.map_legend.configure(text=t(
            "Blocks: files, by size. {shade} blue: fits better. Amber: worth a look. Red edge: personal data.",
            shade=t("Brighter" if self.theme == "dark" else "Darker")) if blocks
            else t("Each dot is a file, placed by content similarity. Hollow dots are in Misc."))
        width, height = self.map.winfo_width(), self.map.winfo_height()
        if not self.plan or width < 20 or height < 20:
            return
        (self._draw_blocks if blocks else self._draw_dots)(width, height)

    def _fit_color(self, folder, score, cutoff, lo, hi):
        c = self.colors
        if folder in (MISC_FOLDER, LEFT) or score is None:
            return c["neutral"]
        if score < cutoff:
            return c["weak"]
        ramp = c["ramp"]
        return ramp[round((score - lo) / (hi - lo) * (len(ramp) - 1))] if hi > lo else ramp[-1]

    def _draw_blocks(self, width, height):
        c, canvas, plan = self.colors, self.map, self.plan
        sizes, scores = plan["sizes"], plan["scores"]
        groups = [(name, files) for name, files in self._groups() if files]
        weights = [sum(max(sizes.get(f, 0), 1) for f in files) for _, files in groups]
        order = sorted(range(len(groups)), key=lambda i: -weights[i])
        selected_folder, selected = self._selected_folder(), set(self._selected_files())
        cutoff = self._weak_cutoff()
        placed = [s for name, files in groups if name not in (MISC_FOLDER, LEFT) for f in files
                  if (s := scores.get(f)) is not None]
        lo, hi = (min(placed), max(placed)) if placed else (0, 1)
        font = self.fonts["small_bold"]
        header = font.metrics("linespace") + 6
        for i, (fx, fy, fw, fh) in zip(order, _squarify([weights[i] for i in order], 0, 0, width, height)):
            name, files = groups[i]
            x0, y0, x1, y1 = fx + 2, fy + 2, fx + fw - 2, fy + fh - 2  # a 2 px surface gap between folders
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            chosen = name == selected_folder
            box = canvas.create_rectangle(x0, y0, x1, y1, fill=c["folder_bg"], width=2 if chosen else 1,
                                          outline=c["mark"] if chosen else c["border"])
            self.map_items[box] = ("folder", name)
            top = y0 + 2
            if y1 - y0 > 2 * header and x1 - x0 > 48:
                label = name if name == MISC_FOLDER else self._label(name)  # the long Misc label is for the list
                text = _fit(f"{label} · {_size(sum(sizes.get(f, 0) for f in files))}", font, x1 - x0 - 12)
                self.map_items[canvas.create_text(x0 + 6, y0 + header / 2 + 1, text=text, anchor="w",
                                                  fill=c["text"], font=font)] = ("folder", name)
                top = y0 + header
            ordered = sorted(files, key=lambda f: -max(sizes.get(f, 0), 1))
            cells = _squarify([max(sizes.get(f, 0), 1) for f in ordered], x0 + 2, top, x1 - x0 - 4, y1 - top - 2)
            for file, (x, y, w, h) in zip(ordered, cells):
                if w < 4 or h < 4:  # too small to see or click
                    continue
                outline = c["text"] if file in selected else c["danger"] if plan["sensitive"].get(file) else ""
                cell = canvas.create_rectangle(x + 1, y + 1, x + w - 1, y + h - 1, width=2 if outline else 0, outline=outline,
                                               fill=self._fit_color(name, scores.get(file), cutoff, lo, hi))
                self.map_items[cell] = ("file", file)

    def _draw_dots(self, width, height):
        c, canvas = self.colors, self.map
        pad, selected_folder, selected = 24, self._selected_folder(), set(self._selected_files())
        centres = {}
        for file, x, y in self.plan["map"]:
            folder = self._folder_of(file)
            cx, cy = pad + x * (width - 2 * pad), pad + (1 - y) * (height - 2 * pad)
            centres.setdefault(folder, []).append((cx, cy))
            color = c["mark"] if folder and folder == selected_folder else c["neutral"]
            r = 7 if file in selected else 5
            dot = canvas.create_oval(cx - r, cy - r, cx + r, cy + r, width=2, outline=c["text"] if file in selected else color,
                                     fill="" if folder == MISC_FOLDER else color)
            self.map_items[dot] = ("file", file)
        # Each folder's name at the middle of its dots (Misc is scattered by nature).
        # ponytail: labels can overlap on crowded maps; the selected one is drawn last, on top.
        for folder, points in sorted(centres.items(), key=lambda item: item[0] == selected_folder):
            if folder in (None, MISC_FOLDER):
                continue
            cx, cy = sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)
            chosen = folder == selected_folder
            label = canvas.create_text(cx, cy - 14, text=folder, fill=c["text"] if chosen else c["muted"],
                                       font=self.fonts["small_bold" if chosen else "small"])
            left, _, right, _ = canvas.bbox(label)
            canvas.move(label, max(0, 4 - left) - max(0, right - width + 4), 0)  # keep it inside the map
            self.map_items[label] = ("folder", folder)

    def _map_item(self):
        return self.map_items.get(next(iter(self.map.find_withtag("current")), None))

    def _map_motion(self, event):
        item = self._map_item()
        if item != self.hovered:
            self._map_hover(item, event)

    def _map_hover(self, item, event):
        """A small label with the file (or folder) under the pointer."""
        self.hovered = item
        self.map.delete("hover")
        self.map.configure(cursor="hand2" if item else "")
        if not item or not self.plan:
            return
        kind, name = item
        text = f"{name} · {_size(self.plan['sizes'].get(name))}" if kind == "file" else self._label(name)
        label = self.map.create_text(event.x + 18, event.y + 18, text=text, anchor="nw", fill=self.colors["text"],
                                     font=self.fonts["small"], tags="hover")
        x0, y0, x1, y1 = self.map.bbox(label)
        # Keep it inside the map, flipping to the pointer's other side at the edges.
        dx = -(x1 - x0) - 36 if x1 > self.map.winfo_width() - 6 else 0
        dy = -(y1 - y0) - 36 if y1 > self.map.winfo_height() - 6 else 0
        self.map.move(label, dx, dy)
        x0, y0, x1, y1 = self.map.bbox(label)
        self.map.create_rectangle(x0 - 6, y0 - 3, x1 + 6, y1 + 3, fill=self.colors["surface"],
                                  outline=self.colors["border"], tags="hover")
        self.map.tag_raise(label)

    def _map_click(self, event):
        item = self._map_item()
        if item:
            kind, name = item
            self._select(("f/" if kind == "file" else "d/") + name)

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
        # In a thread, so a long copy doesn't freeze the window (and tempt a
        # force quit mid-move); not a daemon, so closing the window lets the
        # move finish and write its manifest.
        source, target = self.plan["source"], self.plan["target"]
        self._status(t("Copying files…" if copy else "Moving files…"))
        self._background(lambda: organize_files(folders, source, target, copy=copy),
                         lambda manifest: self._applied(manifest, count),
                         label="Copying files…" if copy else "Moving files…", daemon=False)

    def _applied(self, manifest, count):
        self.apply_button.state(["disabled"])  # the plan describes files that have moved; analyze again
        self.plan = None
        self._update_apply()
        self._step(2)
        if not manifest:
            return self._status(t("Nothing was moved."))
        moved = len(read_manifest(manifest))
        self._status(t("Done. You can undo it from History.") if moved == count else
                     t("Done: {moved} of {n} files. The rest were left where they were. You can undo it from History.",
                       moved=moved, n=count))

    def show_history(self):
        window = tk.Toplevel(self)
        window.title(t("History"))
        window.geometry("780x340")
        _title_bar(window, self.theme == "dark")
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)
        table = ttk.Treeview(frame, columns=("when", "files", "where"), show="headings", selectmode="browse")
        for column, heading, width in (("when", t("When"), 160), ("files", t("Files"), 140), ("where", t("Where"), 440)):
            table.heading(column, text=heading, anchor="w")
            table.column(column, width=width)
        bottom = ttk.Frame(frame)
        bottom.pack(side="bottom", fill="x", pady=(10, 0))
        table.pack(fill="both", expand=True)
        empty = ttk.Label(bottom, text=t("No runs yet."), style="Muted.TLabel")
        undo_button = ttk.Button(bottom, text=t("Undo"), style="Accent.TButton", command=lambda: undo())
        undo_button.pack(side="right")

        def refresh(*_):  # Undo only for a run that can still be undone
            manifest = table.focus()
            undo_button.state(["!disabled" if manifest and os.path.exists(manifest) else "disabled"])

        def load():
            table.delete(*table.get_children())
            for entry in read_history():
                manifest = entry.get("manifest", "")
                state = t("undone") if not os.path.exists(manifest) else (t("copied") if entry.get("copy") else t("moved"))
                where = entry.get("source_dir", "")
                if entry.get("target_dir") not in (None, where):
                    where += f" → {entry['target_dir']}"
                table.insert("", "end", iid=manifest, values=(entry.get("time", ""), f"{entry.get('files') or '?'} · {state}", where))
            if table.get_children():
                empty.pack_forget()
            else:
                empty.pack(side="left")
            refresh()

        def undo():
            manifest = table.focus()
            # Only manifests this tool recorded (the table lists nothing else), and not twice.
            if not manifest or not os.path.exists(manifest) or self.busy:
                return
            if not messagebox.askyesno(t("Undo"), t("Put these files back where they were?"), parent=window):
                return

            def done(result):
                total, skipped = result
                self._status(t("Undone.") if not skipped else
                             t("Partly undone: {k} of {n} files were skipped, as they were moved or changed since.",
                               k=skipped, n=total))
                if window.winfo_exists():
                    load()

            # Like Apply: a thread, so moving back from another disk doesn't
            # freeze the window, and not a daemon, so closing it lets the undo
            # finish. An error shows in the status line (_poll).
            self._background(lambda: undo_organize(manifest), done, label="Undoing…", daemon=False)

        table.bind("<<TreeviewSelect>>", refresh)
        load()
        return window, table, undo


def run(analyzer, path=None, into=None, target_dir=None, copy=False, folders=None, theme="auto"):
    App(analyzer, path=path, into=into, target_dir=target_dir, copy=copy, folders=folders, theme=theme).mainloop()
