"""
Interfaz Tkinter para compute_ir.py, compute_sti.py y compute_tr.py: extraer
respuestas al impulso por deconvolucion de Farina, calcular el STI con un wizard
de 5 pasos por sector (equipos, mediciones, senal, ruido de fondo y procesar), y calcular tiempo de
reverberacion (EDT, T20, T30) por banda de octava o tercio de octava.
"""
import json
import os
import re
import threading
import tkinter as tk
from tkinter import filedialog, simpledialog, ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import numpy as np
import soundfile as sf

from compute_ir import Deconvolver, extract_ir, to_mono
import sti_lote
from compute_tr import calcular_tr
from validar import comparar_jnd, parse_aurora_txt

COLOR = "#4a6f8f"   # mismo estilo que barras() de codigo_abel/espectro_octavas_sectores.py
UMBRAL_STI = 0.50   # ISO 7240-19:2007 (reemplaza a la IEC 60849:1998): en el 90 % del area, STI medio >= 0,50 y minimo >= 0,45
_BANDAS = ["125", "250", "500", "1k", "2k", "4k", "8k"]


def _ejes(size, ylabel):
    f = Figure(figsize=size)
    ax = f.add_subplot()
    ax.set_xticks(range(7)); ax.set_xticklabels(_BANDAS, fontsize=8)
    ax.set_xlabel("Octave band [Hz]", fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.yaxis.grid(True, color="0.85", lw=0.4, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return f, ax


def fig_espectro(valores, etiqueta, size=(3.5, 2.3)):
    """Barras por octava de 125 Hz a 8 kHz (7 valores); etiqueta = rótulo del eje Y. Hover y modal."""
    v = np.asarray(valores, float)
    f, ax = _ejes(size, etiqueta)
    ax.bar(range(7), v, color=COLOR, width=0.7, zorder=2)
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylim(min(0.0, v.min() * 1.1), max(1.0, v.max() * 1.1))
    f.tight_layout(pad=0.3)
    return f


def fig_mti(media, sigma, sti, umbral=UMBRAL_STI, size=(3.5, 2.3)):
    """MTI por octava (estilo EASERA): línea con marcadores, banda ±sigma [7] si no es None, umbral rojo punteado
    (UMBRAL_STI, ISO 7240-19:2007) y STI de la fila en la leyenda."""
    m = np.asarray(media, float)
    f, ax = _ejes(size, "MTI")
    if sigma is not None:
        s = np.asarray(sigma, float)
        ax.fill_between(range(7), m - s, m + s, color=COLOR, alpha=0.2, lw=0, zorder=1)
    ax.axhline(umbral, color="red", ls=":", lw=1.2, zorder=2, label=f"STI limit = {umbral:.2f}")
    ax.plot(range(7), m, "o-", color=COLOR, ms=4, lw=1.5, zorder=3, label=f"MTI (STI = {sti:.2f})")
    ax.set_xlim(-0.4, 6.4); ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    f.tight_layout(pad=0.3)
    return f


def fig_ir(ruta, size=(3.5, 2.3)):
    """IR normalizada (arriba) y en dB (abajo). None si no se puede leer o está vacía."""
    try:
        h, sr = sf.read(ruta, always_2d=False)
    except Exception:
        return None
    h = to_mono(h)
    mx = np.max(np.abs(h)) if h.size else 0
    if mx <= 0:
        return None
    h = h / mx
    t = np.arange(len(h)) / sr
    f = Figure(figsize=(size[0], size[1] * 1.6 if size[1] < 3 else size[1]))  # popup chico: más alto; modal: entra en la ventana
    a1 = f.add_subplot(211)
    a2 = f.add_subplot(212, sharex=a1)
    a1.plot(t, h, lw=0.6, color=COLOR)
    a1.set_ylabel("Amplitud normalizada", fontsize=8)
    a2.plot(t, 20 * np.log10(np.maximum(np.abs(h), 1e-12)), lw=0.6, color=COLOR)
    a2.set_ylim(-90, 3)
    a2.set_ylabel("Nivel [dB]", fontsize=8)
    a2.set_xlabel("Tiempo [s]", fontsize=8)
    for a in (a1, a2):
        a.tick_params(labelsize=7)
        a.grid(True, color="0.85", lw=0.4)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    f.tight_layout()
    return f


def guardar_figura(fig, ruta):
    """PNG o PDF según la extensión, 300 dpi, bbox ajustado."""
    fig.savefig(ruta, dpi=300, bbox_inches="tight")


import sys

FROZEN = getattr(sys, "frozen", False)  # True dentro del .exe de PyInstaller
APP_DIR = os.path.dirname(sys.executable if FROZEN else os.path.abspath(__file__))
# En el .exe la configuracion va a %APPDATA%\IR_analyzer (la carpeta temporal del ejecutable se borra al cerrar)
_CFG_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "IR_analyzer") if FROZEN else APP_DIR
os.makedirs(_CFG_DIR, exist_ok=True)
SETTINGS_PATH = os.path.join(_CFG_DIR, "gui_settings.json")
# Rutas del TP4 si existen en esta PC; si no, carpeta del usuario y sin filtro inverso precargado
DEFAULT_OUTDIR = sti_lote.DEF_IR if os.path.isdir(sti_lote.DEF_IR) else os.path.join(os.path.expanduser("~"), "Documents", "IR_analyzer")
_FILTRO_TP4 = r"C:\Users\abell\Documents\UNTREF\2026 1C\IMA\TP4 - STI\mediciones\01_Grabaciones\filtro_inverso.wav"
DEFAULT_FILTRO = _FILTRO_TP4 if os.path.isfile(_FILTRO_TP4) else ""


def _load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_settings(d):
    with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in d.items() if not k.startswith("patron_")}, fh, indent=2)  # claves viejas del patron


class Tooltip:
    """Globo de ayuda minimo: aparece al entrar al widget (o con show()/hide() manuales) y se va al salir."""
    def __init__(self, widget, texto, auto=True):
        self.w, self.texto, self.tip = widget, texto, None
        if auto:
            widget.bind("<Enter>", self.show, add="+")
            widget.bind("<Leave>", self.hide, add="+")

    def show(self, _e=None):
        if self.tip or not self.texto:
            return
        self.tip = tk.Toplevel(self.w)
        self.tip.wm_overrideredirect(True)
        self.tip.geometry(f"+{self.w.winfo_pointerx() + 12}+{self.w.winfo_pointery() + 16}")
        tk.Label(self.tip, text=self.texto, wraplength=360, justify="left", background="#ffffe0", relief="solid",
                 borderwidth=1).pack()

    def hide(self, _e=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("IR Analyzer")
        self.geometry("1000x760")

        self._ultimo_tr = None
        self._ultimo_tr_bands = None
        self._ultimo_tr_band_selected = tk.StringVar()

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        tab_ir = ttk.Frame(nb)
        tab_sti = ttk.Frame(nb)
        tab_tr = ttk.Frame(nb)
        tab_val = ttk.Frame(nb)
        nb.add(tab_ir, text="Extraer IR")
        nb.add(tab_sti, text="STI")
        nb.add(tab_tr, text="TR")
        nb.add(tab_val, text="Validación")

        self._build_tab_ir(tab_ir)
        self._build_tab_sti(tab_sti)
        self._build_tab_tr(tab_tr)
        self._build_tab_val(tab_val)

    # ---------------- Tab: Extraer IR ----------------

    def _build_tab_ir(self, root):
        """Tres paneles en forma de lista, como el paso 1 de STI: filtro inverso, sweeps e IR extraídas.
        Nada precargado. Hover sobre una IR: gráfico normalizado y en dB; clic derecho: Ver gráfico."""
        self.filtro_path = tk.StringVar()
        self.audio_paths = []
        cfg = _load_settings()
        self.outdir = tk.StringVar(value=cfg.get("outdir", DEFAULT_OUTDIR))
        self.ir_seconds = tk.StringVar(value=str(cfg.get("ir_seconds", 2.0)))

        pw = ttk.PanedWindow(root, orient="horizontal")
        pw.pack(fill="both", expand=True, padx=8, pady=4)
        izq = ttk.PanedWindow(pw, orient="vertical")
        pw.add(izq, weight=1)

        def panel(parent, titulo, cargar, vaciar, tip):
            fr = ttk.Frame(parent)
            cab = ttk.Frame(fr)
            cab.pack(fill="x", pady=(0, 2))
            ttk.Label(cab, text=titulo, font=("TkDefaultFont", 9, "bold")).pack(side="left")
            b = ttk.Button(cab, text="Cargar", command=cargar)
            b.pack(side="left", padx=8)
            Tooltip(b, tip)
            d = ttk.Button(cab, text="🗑", width=3, command=vaciar)
            d.pack(side="left")
            Tooltip(d, "Vaciar")
            cuerpo = ttk.Frame(fr)
            cuerpo.pack(fill="both", expand=True)
            t = ttk.Treeview(cuerpo, show="tree", selectmode="browse")
            sc = ttk.Scrollbar(cuerpo, orient="vertical", command=t.yview)
            t.configure(yscrollcommand=sc.set)
            sc.pack(side="right", fill="y")
            t.pack(side="left", fill="both", expand=True)
            return fr, t

        fr, self.ir_tfil = panel(izq, "Filtro inverso", self._ir_cargar_filtro,
                                 lambda: self._ir_poner_filtro(""), "Un archivo WAV con el filtro inverso del sweep.")
        self.ir_tfil.configure(height=2)
        izq.add(fr, weight=0)
        fr, self.ir_tsw = panel(izq, "Sweeps", self._ir_cargar_sweeps, self._ir_vaciar_sweeps,
                                "Grabaciones del sweep. Se pueden cargar varias veces y se acumulan.")
        izq.add(fr, weight=1)
        fr, self.ir_tree = panel(pw, "IR extraídas", self._ir_cargar_irs,
                                 lambda: self.ir_tree.delete(*self.ir_tree.get_children()),
                                 "Agrega IR ya extraídas para verlas.")
        pw.add(fr, weight=1)
        t = self.ir_tree
        t.bind("<Motion>", lambda e: self._w_hover(t, e, None))
        t.bind("<Leave>", lambda _e: self._w_ocultar())
        t.bind("<Button-3>", lambda e: self._w_menu(t, e, None))
        t.bind("<<TreeviewSelect>>", lambda _e: self._w_seguir(t, None))

        f = ttk.Frame(root)
        f.pack(fill="x", padx=8, pady=4)
        ttk.Button(f, text="Carpeta de salida...", command=self.pick_outdir).pack(side="left")
        ttk.Label(f, textvariable=self.outdir).pack(side="left", padx=6)
        f = ttk.Frame(root)
        f.pack(fill="x", padx=8, pady=4)
        ttk.Label(f, text="Duración IR [s]:").pack(side="left")
        ttk.Entry(f, textvariable=self.ir_seconds, width=6).pack(side="left", padx=4)
        self.run_btn = ttk.Button(f, text="Procesar", command=self.run)
        self.run_btn.pack(side="right")
        self.ir_tipo = tk.StringVar(value="lineal")
        for txt, v, tip in (("IR full", "completa", "Toda la deconvolución, con la distorsión armónica en tiempo negativo. Ignora la duración."),
                            ("IR lineal", "lineal", "Solo la parte lineal, desde el pico y con la duración elegida, sin los armónicos. Es la que sirve para STI y TR.")):
            r = ttk.Radiobutton(f, text=txt, value=v, variable=self.ir_tipo)
            r.pack(side="right", padx=6)
            Tooltip(r, tip)

        self.log = tk.Text(root, height=5)
        self.log.pack(fill="x", padx=8, pady=4)

    def _ir_poner_filtro(self, p):
        self.filtro_path.set(p)
        self.ir_tfil.delete(*self.ir_tfil.get_children())
        if p:
            self.ir_tfil.insert("", "end", iid=p, text=os.path.basename(p))

    def _ir_cargar_filtro(self):
        ps = self._w_pedir("filtro", "Filtro inverso")
        if ps:
            self._ir_poner_filtro(ps[0])

    def _ir_cargar_sweeps(self):
        for p in sorted(self._w_pedir("sweep", "Sweeps a procesar"), key=sti_lote.natural):
            if p not in self.audio_paths:
                self.audio_paths.append(p)
                self.ir_tsw.insert("", "end", iid=p, text=os.path.basename(p))

    def _ir_vaciar_sweeps(self):
        self.audio_paths = []
        self.ir_tsw.delete(*self.ir_tsw.get_children())

    def _ir_agregar_ir(self, p):
        if not self.ir_tree.exists(p):
            self.ir_tree.insert("", "end", iid=p, text=os.path.basename(p))

    def _ir_cargar_irs(self):
        for p in sorted(self._w_pedir("ir_vista", "IR a visualizar"), key=sti_lote.natural):
            self._ir_agregar_ir(p)

    def pick_outdir(self):
        p = filedialog.askdirectory(title="Carpeta de salida")
        if p:
            self.outdir.set(p)
            _save_settings({**_load_settings(), "outdir": p})

    def print_log(self, msg):
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    def run(self):
        if not self.filtro_path.get():
            self.print_log("Falta elegir el filtro inverso.")
            return
        if not self.audio_paths:
            self.print_log("Falta elegir los audios a procesar.")
            return
        try:
            ir_seconds = float(self.ir_seconds.get())
        except ValueError:
            self.print_log("Duración IR inválida.")
            return
        if ir_seconds <= 0:
            self.print_log("La duración de la IR debe ser mayor que 0.")
            return
        _save_settings({**_load_settings(), "ir_seconds": ir_seconds})

        self.run_btn.config(state="disabled")
        self.log.delete("1.0", "end")
        threading.Thread(target=self.process, args=(ir_seconds, self.ir_tipo.get() == "completa"), daemon=True).start()

    def process(self, ir_seconds, completa=False):
        outdir = self.outdir.get() or DEFAULT_OUTDIR
        os.makedirs(outdir, exist_ok=True)

        f, sr = sf.read(self.filtro_path.get(), always_2d=False)
        f = to_mono(f)
        dec = Deconvolver(f)
        self.after(0, self.print_log, f"Filtro: {os.path.basename(self.filtro_path.get())} ({len(f)} muestras, {sr} Hz)")

        for i, path in enumerate(self.audio_paths, 1):
            rec, sr_r = sf.read(path, always_2d=False)
            if sr_r != sr:
                self.after(0, self.print_log, f"  [SKIP] {os.path.basename(path)}: sr {sr_r} != filtro {sr}")
                continue
            rec = to_mono(rec)
            full = dec(rec)
            # inicio = final del filtro, fin = duración fija, normalizada, PCM_24
            # completa: toda la salida de la deconvolución (armónicos en tiempo negativo incluidos)
            ir, start, peak = extract_ir(full, sr, 0, ir_seconds, start_mode="full" if completa else "filter",
                                         end_mode="full" if completa else "fixed", inv_filter_len=dec.lf)
            mx = np.max(np.abs(ir))
            if mx > 0:
                ir = ir / mx * 0.5

            stem, _ = os.path.splitext(os.path.basename(path))
            out_path = os.path.join(outdir, stem + ("_IR_full.wav" if completa else "_IR.wav"))
            sf.write(out_path, ir.astype("float32"), sr, subtype="PCM_24")
            self.after(0, self._ir_agregar_ir, out_path)
            self.after(0, self.print_log,
                       f"  [{i}/{len(self.audio_paths)}] {stem}  ->  inicio@{start/sr:.3f}s  pico@{peak/sr:.3f}s  IR={len(ir)/sr:.2f}s")

        self.after(0, self.print_log, "\nListo. Salida en: " + outdir)
        self.after(0, lambda: self.run_btn.config(state="normal"))

    # ---------------- Tab: STI (wizard de 3 pasos, un sector por vez) ----------------

    _PASOS = ["Paso 1 de 3: Equipos y mediciones", "Paso 2 de 3: Señal y ruido", "Paso 3 de 3: Resultados STI"]
    _ROL = {"senal": "Señal", "ruido": "Ruido"}
    _OCT = ["125 Hz", "250 Hz", "500 Hz", "1 kHz", "2 kHz", "4 kHz", "8 kHz"]

    def _build_tab_sti(self, root):
        self.w_equipos, self.w_paso, self.w_res = [], 0, []  # nada precargado: el usuario carga todo
        self.w_arch, self.w_asign, self.w_cache = {}, {"senal": {}, "ruido": {}}, {}  # archivos por equipo, equipo de cada audio, niveles ya medidos
        self.w_ls = self.w_ln = self.w_out = None  # resultados de los pasos 2 y 3
        self.w_gen = 0
        self.w_masking = tk.BooleanVar(value=True)
        self.w_ajustar = tk.BooleanVar(value=True)
        self.w_titulo = ttk.Label(root, font=("TkDefaultFont", 11, "bold"))
        self.w_titulo.pack(anchor="w", padx=8, pady=4)
        cont = ttk.Frame(root)
        cont.pack(fill="both", expand=True)
        self.w_pages = [ttk.Frame(cont) for _ in self._PASOS]
        self._w_build1(self.w_pages[0])
        self._w_build2(self.w_pages[1])
        self._w_build3(self.w_pages[2])
        nav = ttk.Frame(root)
        nav.pack(fill="x", padx=8, pady=4)
        self.w_ant = ttk.Button(nav, text="Anterior", command=lambda: self._w_ir_paso(self.w_paso - 1))
        self.w_ant.pack(side="left")
        self.w_sig = ttk.Button(nav, text="Siguiente", command=self._w_siguiente)
        self.w_sig.pack(side="right")
        self.w_logbox = tk.Text(root, height=5)
        self.w_logbox.pack(fill="x", padx=8, pady=4)
        self._w_ir_paso(0)

    def w_print(self, msg):
        self.w_logbox.insert("end", msg + "\n")
        self.w_logbox.see("end")

    def _w_pedir(self, kind, title):
        cfg = _load_settings()
        ps = filedialog.askopenfilenames(title=title, initialdir=cfg.get("dir_" + kind) or None,
                                         filetypes=[("WAV", "*.wav *.WAV")])
        if ps:
            _save_settings({**cfg, "dir_" + kind: os.path.dirname(ps[0])})
        return list(ps)

    def _w_hilo(self, trabajo, listo, btn=None):
        """Corre trabajo() en un thread; listo(resultado) se ejecuta en el hilo de la GUI. Si falla rehabilita btn."""
        def run():
            try:
                r = trabajo()
            except Exception as e:
                self.after(0, self.w_print, f"ERROR: {e}")
                if btn:
                    self.after(0, lambda: btn.config(state="normal"))
                return
            self.after(0, listo, r)
        threading.Thread(target=run, daemon=True).start()

    def _w_ir_paso(self, n):
        self.w_paso = max(0, min(2, n))
        for p in self.w_pages:
            p.pack_forget()
        self.w_pages[self.w_paso].pack(fill="both", expand=True)
        self.w_titulo.config(text=self._PASOS[self.w_paso])
        self.w_ant.config(state="normal" if self.w_paso else "disabled")
        self.w_sig.config(state="normal" if self.w_paso < 2 else "disabled")
        if self.w_paso == 1:   # Ls y Ln se calculan solos
            if self.w_ls is None:
                self._w_calc_ls()
            elif self.w_ln is None:
                self._w_calc_ln()
        elif self.w_paso == 2 and self.w_ls and self.w_ln:
            self._w_metodo3()   # el STI se calcula solo si los datos cambiaron
            self._w_procesar()

    def _w_siguiente(self):
        p = self.w_paso
        if p == 0 and not any(e.K is not None for e in self.w_equipos):
            return self.w_print("Falta calibrar un equipo.")
        if p == 0 and not self._w_verificar():
            return
        if p == 1 and not (self.w_ls and self.w_ln):
            return self.w_print("Ls y Ln no están listas.")
        self._w_ir_paso(p + 1)

    # Paso 1: equipos, calibración y mediciones del sector
    def _w_build1(self, pg):
        f = ttk.Frame(pg)
        f.pack(fill="x", padx=8, pady=4)
        ttk.Label(f, text="Cantidad de equipos:").pack(side="left")
        self.w_n = tk.IntVar(value=len(self.w_equipos))
        sb = ttk.Spinbox(f, from_=0, to=40, width=5, textvariable=self.w_n)
        sb.pack(side="left", padx=4)
        sb.bind("<Return>", lambda _e: self._w_cambiar_n())
        ttk.Button(f, text="Cargar equipamiento", command=self._w_cambiar_n).pack(side="left", padx=8)   # arma la grilla, una fila por equipo
        ttk.Button(f, text="Asignar calibraciones...", command=lambda: self._w_asignar_tonos()).pack(side="left", padx=4)
        ttk.Label(f, text="Sector:").pack(side="left", padx=(16, 0))
        self.w_sec = tk.StringVar()
        en = ttk.Entry(f, textvariable=self.w_sec, width=14)
        en.pack(side="left", padx=6)
        Tooltip(en, "Un sector por vez: A, B, C, Frontal.")
        hs, vs = ttk.Scrollbar(pg, orient="horizontal"), ttk.Scrollbar(pg, orient="vertical")   # la grilla ancha se desplaza, sin achicar textos
        cv = tk.Canvas(pg, highlightthickness=0, height=320, xscrollcommand=hs.set, yscrollcommand=vs.set)
        hs.config(command=cv.xview); vs.config(command=cv.yview)
        hs.pack(side="bottom", fill="x"); vs.pack(side="right", fill="y"); cv.pack(side="left", fill="both", expand=True)
        self.w_cv, self.w_cel = cv, {}   # w_cel: (id equipo, columna) -> (etiqueta, tooltip) de cada celda de archivos
        self.w_hoja = ttk.Frame(cv)
        cv.create_window(0, 0, window=self.w_hoja, anchor="nw")
        self.w_hoja.bind("<Configure>", lambda _e: cv.config(scrollregion=cv.bbox("all")))
        self._w_dibujar_equipos()

    def _w_cambiar_n(self):
        try:
            n = min(40, max(0, int(self.w_n.get())))
        except (tk.TclError, ValueError):   # campo vacio o mal tipeado
            return self.w_print("Cantidad de equipos: escribir un número entero.")
        del self.w_equipos[n:]
        while len(self.w_equipos) < n:
            self.w_equipos.append(sti_lote.Equipo(""))
        self._w_dibujar_equipos()

    def _w_dibujar_equipos(self):
        """Grilla editable: una fila por equipo, columnas separadas por líneas verticales. Los Entry escriben directo en el Equipo."""
        pos = (self.w_cv.xview()[0], self.w_cv.yview()[0])   # el scroll se conserva al redibujar
        for w in self.w_hoja.winfo_children():
            w.destroy()
        self.w_cel = {}
        n = len(self.w_equipos)
        col = lambda j: 2 * j   # columnas pares con datos; las impares tienen la línea vertical
        for j, t in enumerate(("Nombre", "Calibración", "Nivel [dBFS]", "Ref [dB SPL]", "K [dB]")):
            lb = ttk.Label(self.w_hoja, text=t, font=("TkDefaultFont", 9, "bold"))
            lb.grid(row=0, column=col(j), padx=4)
            tip = {"Nombre": "Etiqueta que se busca en los archivos (mic_1, svan, ecm8000).", "Calibración": "Tono de 94 dB SPL a 1 kHz.",
                   "Ref [dB SPL]": "Nivel del calibrador en dB SPL (94 por defecto). Se puede editar.",
                   "K [dB]": "Factor de calibración: SPL = dBFS + K, con K = Ref − Nivel del tono."}.get(t)
            if tip:
                Tooltip(lb, tip)
        for j, (t, cmd, tip) in enumerate((("IR", self._w_cargar_lotes, "Asigna cada IR al equipo cuyo Nombre está en el archivo."),
                                           ("Señal", self._w_cargar_senal, None), ("Ruido", self._w_cargar_ruido, None)), 5):
            f = ttk.Frame(self.w_hoja)
            f.grid(row=0, column=col(j), sticky="w", padx=6)
            ttk.Label(f, text=t, font=("TkDefaultFont", 9, "bold")).pack(side="left")
            b = ttk.Button(f, text="Cargar", command=cmd)
            b.pack(side="left", padx=8)
            if tip:
                Tooltip(b, tip)
            d = ttk.Button(f, text="🗑", width=3, command=lambda k=("ir", "senal", "ruido")[j - 5]: self._w_limpiar_col(k))
            d.pack(side="left")
            Tooltip(d, "Vaciar columna")
        for j in range(1, 8):
            ttk.Separator(self.w_hoja, orient="vertical").grid(row=0, column=2 * j - 1, rowspan=n + 1, sticky="ns")
        for i, e in enumerate(self.w_equipos, 1):
            nom, ref = tk.StringVar(value=e.nombre), tk.StringVar(value=f"{e.ref:g}")
            k = ttk.Label(self.w_hoja, width=8, text=f"{e.K:.2f}" if e.K is not None else "")
            nom.trace_add("write", lambda *_, e=e, v=nom: setattr(e, "nombre", v.get().strip()))

            def cambia_ref(*_, e=e, v=ref, k=k):
                try:
                    e.ref = float(v.get().replace(",", "."))
                except ValueError:
                    return
                k.config(text=f"{e.K:.2f}" if e.K is not None else "")
            ref.trace_add("write", cambia_ref)
            fn = ttk.Frame(self.w_hoja)
            fn.grid(row=i, column=col(0), padx=4, pady=1, sticky="w")
            ttk.Button(fn, text="✕", width=2, command=lambda e=e: self._w_borrar_equipo(e)).pack(side="left")
            ttk.Entry(fn, textvariable=nom, width=18).pack(side="left", padx=(2, 0))
            fc = ttk.Frame(self.w_hoja)
            fc.grid(row=i, column=col(1), padx=4, sticky="w")
            ttk.Button(fc, text="Cargar...", command=lambda e=e: self._w_cargar_cal(e)).pack(side="left")
            ttk.Label(fc, width=22, text=os.path.basename(e.tono)).pack(side="left", padx=4)
            ttk.Label(self.w_hoja, width=8, text=f"{e.L:.2f}" if e.L is not None else "").grid(row=i, column=col(2))
            ttk.Entry(self.w_hoja, textvariable=ref, width=8).grid(row=i, column=col(3), padx=4)
            k.grid(row=i, column=col(4))
            for j, kk in enumerate(("ir", "senal", "ruido"), 5):
                self._w_celda(self.w_hoja, i, col(j), e, kk)
        self.update_idletasks()
        self.w_cv.xview_moveto(pos[0]); self.w_cv.yview_moveto(pos[1])

    def _w_borrar_equipo(self, e):
        self.w_equipos[:] = [q for q in self.w_equipos if q is not e]   # por identidad: Equipo es dataclass y las filas vacias son iguales
        self.w_n.set(len(self.w_equipos))
        self._w_invalidar()
        self._w_dibujar_equipos()

    def _w_log_asig(self, n, sin):
        """Una línea: cuántos se asignaron y cuántos quedaron sin asignar (con los primeros nombres)."""
        nom = [os.path.basename(p) for p in sin]
        self.w_print(f"{n} asignados, {len(sin)} sin asignar" + (": " + ", ".join(nom[:5]) + (" ..." if len(nom) > 5 else "") if sin else ""))

    def _w_asignar_tonos(self, paths=None):
        """Un tono por fila según su Nombre; los que sobran se reparten en orden entre las filas sin nombre (que toman la etiqueta del archivo)."""
        paths = sorted(paths if paths is not None else self._w_pedir("tono", "Tonos de calibración (94 dB SPL, 1 kHz)"), key=sti_lote.natural)
        filas = {e.nombre: e for e in self.w_equipos if e.nombre}
        asig, sin = sti_lote.asignar_por_nombre(paths, list(filas))
        nuevos = []
        for n, ps in asig.items():
            filas[n].tono, filas[n].L = ps[0], None
            nuevos.append(filas[n])
        for e, p in zip([e for e in self.w_equipos if not e.nombre], list(sin)):
            e.tono, e.L = p, None
            e.nombre = sti_lote.equipo_de(p) or os.path.splitext(os.path.basename(p))[0]
            nuevos.append(e)
            sin.remove(p)
        self._w_log_asig(len(nuevos), sin)
        if nuevos:
            self._w_dibujar_equipos()
            self._w_medir(nuevos)

    def _w_cargar_cal(self, e):
        ps = self._w_pedir("tono", "Tono de calibración (94 dB SPL, 1 kHz)")
        if ps:
            e.tono, e.L = ps[0], None
            e.nombre = e.nombre or sti_lote.equipo_de(ps[0]) or os.path.splitext(os.path.basename(ps[0]))[0]
            self._w_dibujar_equipos()
            self._w_medir([e])

    def _w_medir(self, eq=None):
        self.w_print("Midiendo tonos...")

        def listo(_):
            self._w_dibujar_equipos()
            self.w_print("Calibración lista.")
        self._w_hilo(lambda: sti_lote.medir_equipos(eq or self.w_equipos), listo)

    def _w_a(self, e):
        """Archivos cargados del equipo e: {'ir': [...], 'senal': [...], 'ruido': [...]}."""
        return self.w_arch.setdefault(id(e), dict(ir=[], senal=[], ruido=[]))

    def _w_nombrados(self, k=None):
        return [e for e in self.w_equipos if e.nombre]

    def _w_invalidar(self):
        self.w_ls = self.w_ln = self.w_out = None
        self.w_tls.delete(*self.w_tls.get_children())
        self.w_tln.delete(*self.w_tln.get_children())
        self.w_tsnr.delete(*self.w_tsnr.get_children())
        self.w_tr.delete(*self.w_tr.get_children())
        self.w_exportar.config(state="disabled")

    def _w_adivinar(self, p, e):
        """Equipo que grabó el audio: el que figura en su nombre de archivo (p. ej. svan, ecm8000) o, si no, el de la fila donde se cargó."""
        a, _ = sti_lote.asignar_por_nombre([p], [q.nombre for q in self.w_equipos if q.nombre])
        return next(iter(a), e.nombre)

    def _w_agregar(self, k, e, paths=None):
        """Suma archivos a la fila e (los ya cargados se conservan)."""
        paths = paths if paths is not None else self._w_pedir(k, {"ir": "IR", "senal": "Audios de señal", "ruido": "Audios de ruido de fondo"}[k])
        self._w_sumar(k, [e], paths)

    def _w_sumar(self, k, filas, paths, equipo=None):
        paths = [os.path.normpath(os.path.abspath(p)) for p in sorted(paths, key=sti_lote.natural)]
        for e in filas:
            a = self._w_a(e)
            a[k] += [p for p in paths if p not in a[k]]
            if k != "ir":
                for p in paths:
                    if equipo:
                        self.w_asign[k][p] = equipo
                    else:
                        self.w_asign[k].setdefault(p, self._w_adivinar(p, e))
        if paths:
            self._w_invalidar()
            for e in filas:
                self._w_refrescar_celda(e, k)

    def _w_cargar_lotes(self, k="ir", paths=None):
        """Pide los archivos (columna k: 'ir', 'senal' o 'ruido'); cada uno va a la fila cuyo Nombre aparece en el nombre del archivo."""
        paths = paths if paths is not None else self._w_pedir(k, {"ir": "IR", "senal": "Audios de señal", "ruido": "Audios de ruido de fondo"}[k])
        filas = {e.nombre: e for e in self._w_nombrados()}
        asig, sin = sti_lote.asignar_por_nombre(paths, list(filas))
        for n, ps in asig.items():
            self._w_sumar(k, [filas[n]], ps)
        self._w_log_asig(sum(map(len, asig.values())), sin)

    def _w_cargar_senal(self, modo=None, paths=None, equipo=None, k="senal"):
        """'ind' = un archivo por mic segun su nombre (medicion directa); 'unica' = los mismos a todos (promedio + ajuste).
        k = 'senal' o 'ruido'. En 'unica' se pregunta el equipo que grabo (salvo que venga dado)."""
        modo = modo or self._w_preguntar_modo(k)
        if modo == "ind":
            self._w_cargar_lotes(k, paths)
        elif modo == "unica":
            self._w_asignar_todos(k, paths, equipo)

    def _w_cargar_ruido(self, **kw):
        self._w_cargar_senal(k="ruido", **kw)

    def _w_pedir_equipo(self, p):
        """Modal 'Equipo que grabó:' preseleccionado con el equipo adivinado; None si se cancela."""
        nom = self._w_con_k()
        if not nom:
            return None
        d = tk.Toplevel(self); d.title("Equipo"); d.transient(self); d.resizable(False, False)
        ini = self._w_adivinar(p, self._w_nombrados()[0]) if self._w_nombrados() else nom[0]
        v, out = tk.StringVar(value=ini if ini in nom else nom[0]), []
        ttk.Label(d, text="Equipo que grabó:").pack(anchor="w", padx=10, pady=(10, 2))
        ttk.Combobox(d, textvariable=v, values=nom, state="readonly", width=24).pack(padx=10)
        b = ttk.Frame(d); b.pack(anchor="e", padx=10, pady=10)
        ok = lambda *_: (out.append(v.get()), d.destroy())
        ttk.Button(b, text="Aceptar", command=ok).pack(side="left", padx=4)
        ttk.Button(b, text="Cancelar", command=d.destroy).pack(side="left")
        d.bind("<Return>", ok); d.bind("<Escape>", lambda *_: d.destroy())
        d.grab_set(); self.wait_window(d)
        return out[0] if out else None

    _PREGUNTA = {"senal": "¿Para cada micrófono usted desea cargar una señal independiente o una señal única para todos que mide el promedio de señal en el sector a evaluar?",
                 "ruido": "¿Para cada micrófono usted desea cargar un ruido de fondo independiente o uno único para todos que mide el promedio en el sector a evaluar?"}

    def _w_preguntar_modo(self, k="senal"):
        """Modal con la pregunta de señal o ruido; 'ind', 'unica' o None si se cancela."""
        d = tk.Toplevel(self); d.title(self._ROL[k]); d.transient(self); d.resizable(False, False)
        out = []
        ttk.Label(d, wraplength=520, justify="left", text=self._PREGUNTA[k]).pack(padx=12, pady=(12, 8))
        b = ttk.Frame(d); b.pack(pady=(0, 12))
        for t, m in (("Independientes", "ind"), ("Única", "unica")):
            ttk.Button(b, text=t, command=lambda m=m: (out.append(m), d.destroy())).pack(side="left", padx=6)
        d.bind("<Escape>", lambda *_: d.destroy())
        d.grab_set(); self.wait_window(d)
        return out[0] if out else None

    def _w_asignar_todos(self, k, paths=None, equipo=None):
        """Agrega los archivos elegidos a todas las filas (los mismos audios en cada mic) con el equipo que los grabó."""
        paths = paths if paths is not None else self._w_pedir(k, "Audios para todos los equipos")
        if not paths:
            return
        equipo = equipo or self._w_pedir_equipo(paths[0])
        if equipo:   # Cancelar no carga nada
            self._w_sumar(k, self._w_nombrados(k), paths, equipo)

    def _w_limpiar(self, k, e):
        self._w_a(e)[k] = []
        if k != "ir":
            usados = {p for q in self.w_equipos for p in self._w_a(q)[k]}
            self.w_asign[k] = {p: v for p, v in self.w_asign[k].items() if p in usados}
        self._w_invalidar()
        self._w_refrescar_celda(e, k)

    def _w_limpiar_col(self, k):
        """Vacía la columna k (ir, senal o ruido) en todas las filas."""
        for e in self.w_equipos:
            self._w_a(e)[k] = []
        if k != "ir":
            self.w_asign[k] = {}
        self._w_invalidar()
        for e in self.w_equipos:
            self._w_refrescar_celda(e, k)

    def _w_refrescar_celda(self, e, k):
        """Actualiza solo la cantidad y el tooltip de la celda (e, k), sin redibujar la grilla."""
        if (id(e), k) in self.w_cel:
            lb, tip = self.w_cel[(id(e), k)]
            a = self._w_a(e)[k]
            lb.config(text=f"{len(a)} archivo{'s' if len(a) != 1 else ''}")
            tip.texto = "\n".join(os.path.basename(p) for p in a)

    def _w_celda(self, parent, r, c, e, k):
        """Celda de una grilla: Agregar..., tacho (vaciar) y la cantidad cargada (tooltip con los nombres)."""
        a = self._w_a(e)[k]
        f = ttk.Frame(parent)
        f.grid(row=r, column=c, padx=6, pady=1, sticky="w")
        ttk.Button(f, text="Agregar...", command=lambda: self._w_agregar(k, e)).pack(side="left")
        b = ttk.Button(f, text="🗑", width=3, command=lambda: self._w_limpiar(k, e))
        b.pack(side="left", padx=2)
        Tooltip(b, "Vaciar")
        lb = ttk.Label(f, width=14, text=f"{len(a)} archivo{'s' if len(a) != 1 else ''}")
        lb.pack(side="left", padx=4)
        self.w_cel[(id(e), k)] = (lb, Tooltip(lb, "\n".join(os.path.basename(p) for p in a)))

    def _w_con_k(self):
        """Nombres de los equipos calibrados (para elegir el equipo de un audio)."""
        return [e.nombre for e in self.w_equipos if e.nombre and e.K is not None]

    def _w_eqs(self, k=None):
        return [dict(nombre=e.nombre, **self._w_a(e)) for e in self._w_nombrados(k)]

    def _w_verificar(self):
        """Devuelve (sector, K) o None (con aviso en el log) si falta algo en el paso 1."""
        sec = self.w_sec.get().strip()
        nom = [e.nombre for e in self._w_nombrados()]
        if not sec:
            self.w_print("Falta el sector.")
        elif len(set(nom)) < len(nom):
            self.w_print("Nombres repetidos.")
        elif not any(self._w_a(e)["ir"] for e in self._w_nombrados()):
            self.w_print("Falta cargar IR.")
        else:
            return sec, sti_lote.k_por_equipo([e for e in self.w_equipos if e.nombre])

    # Paso 2: Señal (Ls, SNR) y ruido (Ln)
    def _w_build2(self, pg):
        tit = lambda t: ttk.Label(pg, text=t, font=("TkDefaultFont", 9, "bold")).pack(anchor="w", padx=8, pady=(4, 0))
        tit("Señal (Ls)")
        self.w_met = ttk.Label(pg, foreground="#666")   # se calcula solo al entrar o al cambiar un equipo
        self.w_met.pack(anchor="w", padx=8)
        self.w_tls = self._w_arbol(pg, tuple(self._OCT) + ("Global", "Corr. global"), 6, "$L_{eq}$ [dB]")
        tit("Ruido de fondo (Ln)")
        self.w_tln = self._w_arbol(pg, tuple(self._OCT) + ("Global",), 6, "$L_{eq}$ [dB]")
        tit("SNR")
        self.w_tsnr = self._w_arbol(pg, tuple(self._OCT) + ("Global",), 6, "SNR [dB]")

    def _w_arbol(self, pg, cols, h, ylabel=None):
        fr = ttk.Frame(pg)
        fr.pack(fill="both", expand=True, padx=8, pady=4)
        t = ttk.Treeview(fr, columns=cols, height=h)
        sc = ttk.Scrollbar(fr, orient="vertical", command=t.yview)
        t.configure(yscrollcommand=sc.set)
        sc.pack(side="right", fill="y")
        t.heading("#0", text="Nombre")
        t.column("#0", width=200, stretch=False)
        for c in cols:
            t.heading(c, text=c)
            t.column(c, width=90 if c == "Corr. global" else 62, anchor="center", stretch=False)
        t.tag_configure("res", font=("TkDefaultFont", 9, "bold"), background="#e8e8e8")
        t.pack(side="left", fill="both", expand=True)
        t.bind("<Button-3>", lambda e: self._w_menu(t, e, ylabel))
        t.bind("<<TreeviewSelect>>", lambda _e: self._w_seguir(t, ylabel))   # la ventana del gráfico sigue a la fila elegida
        if cols[0] == "125 Hz" and ylabel:   # tablas por octava: gráfico al pasar el mouse
            t.bind("<Motion>", lambda e: self._w_hover(t, e, ylabel))
            t.bind("<Leave>", lambda _e: self._w_ocultar())
        return t

    def _w_hover(self, t, e, ylabel):
        fila = t.identify_row(e.y)
        if fila == getattr(self, "w_fila", None) and t is getattr(self, "w_arbol_hv", None):
            return
        self._w_ocultar()
        self.w_fila, self.w_arbol_hv = fila, t
        if fila:
            self.w_hv = self.after(300, self._w_mostrar_popup, t, fila, ylabel, e.x_root + 15, e.y_root + 15)

    def _w_fig_fila(self, t, fila, ylabel, size):
        """Figura de la fila (None si no tiene gráfico, p. ej. 'σ'): la usan el popup del hover y el modal."""
        if t is self.ir_tree:
            return fig_ir(fila, size)
        if t is self.w_tr:
            if fila not in self.w_hv_datos:
                return None
            mti, sti, sd = self.w_hv_datos[fila]
            return fig_mti(mti, sd, sti, UMBRAL_STI, size)
        try:
            return fig_espectro([float(a) for a in t.item(fila, "values")[:7]], ylabel, size)
        except ValueError:
            return None

    def _w_mostrar_popup(self, t, fila, ylabel, x, y):
        fig = self._w_fig_fila(t, fila, ylabel, (3.5, 2.3))
        if fig is None:
            return
        if not hasattr(self, "w_pop"):
            self.w_pop = tk.Toplevel(self)
            self.w_pop.overrideredirect(True)
        if hasattr(self, "w_pop_cv"):
            self.w_pop_cv.get_tk_widget().destroy()
        self.w_pop_cv = FigureCanvasTkAgg(fig, master=self.w_pop)
        self.w_pop_cv.get_tk_widget().pack()
        self.w_pop.geometry(f"+{x}+{y}")
        self.w_pop.deiconify()
        self.w_pop_cv.draw_idle()

    def _w_menu(self, t, e, ylabel):
        """Clic derecho: 'Ver gráfico' (deshabilitado en filas sin gráfico)."""
        fila = t.identify_row(e.y)
        if not fila:
            return
        t.selection_set(fila)
        self._w_ocultar()
        m = tk.Menu(self, tearoff=0)
        ok = self._w_fig_fila(t, fila, ylabel, (3.5, 2.3)) is not None
        m.add_command(label="Ver gráfico", state="normal" if ok else "disabled",
                      command=lambda: self._w_modal(t, fila, ylabel))
        m.tk_popup(e.x_root, e.y_root)

    def _w_nombre(self, t, fila):
        """Nombre sugerido: prefijo de la tabla + ruta de la fila (p. ej. MTI_Sector_A_mic_1, Ls_mic_3)."""
        if t is self.ir_tree:
            return os.path.splitext(os.path.basename(fila))[0]
        ruta = []
        while fila:
            ruta.insert(0, t.item(fila, "text"))
            fila = t.parent(fila)
        pref = "MTI" if t is self.w_tr else {self.w_tls: "Ls", self.w_tln: "Ln", self.w_tsnr: "SNR"}[t]
        return re.sub(r"[^A-Za-z0-9]+", "_", "_".join([pref] + ruta)).strip("_")

    def _w_modal(self, t, fila, ylabel):
        """Ventana del gráfico, no modal: se puede seguir usando la GUI y se actualiza al elegir otra fila (_w_seguir).
        Una sola ventana; barra de matplotlib (zoom, guardar) y 'Guardar…' (PNG o PDF, 300 dpi)."""
        w = getattr(self, "w_gv", None)
        if w is None or not w.winfo_exists():
            w = self.w_gv = tk.Toplevel(self)
            w.geometry("700x480")
            ttk.Button(w, text="Guardar…", command=lambda: self._w_guardar_fig(self.w_gv_fig, w.title())).pack(side="bottom", anchor="e", padx=6, pady=4)
            self.w_gv_cv = None
        return self._w_gv_mostrar(t, fila, ylabel)

    def _w_gv_mostrar(self, t, fila, ylabel):
        fig = self._w_fig_fila(t, fila, ylabel, (6.5, 4.2))
        if fig is None:
            return None
        w = self.w_gv
        if self.w_gv_cv is not None:
            self.w_gv_tb.destroy()
            self.w_gv_cv.get_tk_widget().destroy()
            plt.close(self.w_gv_fig)
        self.w_gv_fig, self.w_gv_cv = fig, FigureCanvasTkAgg(fig, master=w)
        self.w_gv_tb = NavigationToolbar2Tk(self.w_gv_cv, w)
        self.w_gv_cv.get_tk_widget().pack(fill="both", expand=True)
        self.w_gv_cv.draw_idle()
        w.title(self._w_nombre(t, fila))
        return w

    def _w_seguir(self, t, ylabel):
        w = getattr(self, "w_gv", None)
        sel = t.selection()
        if w is not None and w.winfo_exists() and sel:
            self._w_gv_mostrar(t, sel[0], ylabel)

    def _w_guardar_fig(self, fig, nombre):
        r = filedialog.asksaveasfilename(defaultextension=".png", initialfile=nombre + ".png",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
        if r:
            guardar_figura(fig, r)

    def _w_ocultar(self):
        if getattr(self, "w_hv", None):
            self.after_cancel(self.w_hv)
            self.w_hv = None
        self.w_fila = self.w_arbol_hv = None
        if hasattr(self, "w_pop"):
            self.w_pop.withdraw()

    def _w_calc_ls(self):
        v = self._w_verificar()
        if not v:
            return
        sec, K = v
        eqs, asign, cache = self._w_eqs(), dict(self.w_asign["senal"]), self.w_cache
        self._w_invalidar()
        self.w_gen += 1
        gen = self.w_gen
        self.w_print("Calculando Ls...")
        prog = lambda m: self.after(0, self.w_print, m)

        def trabajo():
            filas = sti_lote.filas_de_ir(sec, eqs, prog)
            return filas, sti_lote.ls_posiciones(sec, filas, K, eqs, asign, cache, prog)

        def listo(r):
            if gen != self.w_gen:
                return
            filas, (ngr, pos) = r
            self.w_ls = dict(sector=sec, filas=filas, ngr=ngr, pos=pos)
            self._w_mostrar_ls()
            self.w_print("Ls lista.")
            self._w_calc_ln()
        self._w_hilo(trabajo, listo)

    def _w_mostrar_ls(self):
        """Tabla de señal (Ls por mic y promedio del sector)."""
        x = self.w_ls
        t, pos = self.w_tls, x["pos"]
        t.delete(*t.get_children())
        f1 = lambda v: [f"{a:.1f}" for a in v]
        for P in sorted(pos, key=lambda P: sti_lote.natural(P[1])):
            d = pos[P]
            g = f"{sti_lote.corr_global(d):+.2f}" if d["lsweep"] is not None and d["ref"] is not None else "0.00"
            t.insert("", "end", text=P[1], values=f1(d["ls"]) + [f"{sti_lote.banda(d['ls']):.1f}", g])
        grp = {}
        for P in sorted(pos, key=lambda P: sti_lote.natural(P[1])):
            if pos[P]["metodo"] == sti_lote.M_PROM:
                grp.setdefault(id(pos[P]["ls_grupo"]), []).append(P)
        for ps in grp.values():
            m = 10 * np.log10(np.mean([10 ** (pos[P]["ls"] / 10) for P in ps], axis=0))
            if np.abs(m - pos[ps[0]]["ls_grupo"]).max() > 0.01:   # control interno: la media de las correcciones debe dar 0
                self.w_print("AVISO: la media de Ls del grupo no coincide con Ls del audio.")
            t.insert("", "end", text="Promedio sector" + (f": {', '.join(P[1] for P in ps)}" if len(grp) > 1 else ""), tags=("res",),
                     values=f1(m) + [f"{sti_lote.banda(m):.1f}", ""])
        nom = {sti_lote.M_PROM: "Promedio sector + Ajuste por posición", sti_lote.M_DIR: "Medición directa por posición"}
        gr = {}
        for P in sorted(pos, key=lambda P: sti_lote.natural(P[1])):
            gr.setdefault(nom[pos[P]["metodo"]], []).append(P[1])
        self.w_met.config(text=" · ".join(gr) if len(gr) == 1 else " · ".join(f"{m}: {', '.join(v)}" for m, v in gr.items()))

    def _w_mostrar_ln(self):
        """Una fila por grupo de mics con los mismos audios de ruido: 'Todos' si es un único ruido para todos."""
        ln, pos = self.w_ln, self.w_ls["pos"]
        t = self.w_tln
        t.delete(*t.get_children())
        mics = sorted({P[1] for P in pos}, key=sti_lote.natural)
        grupos = {}
        for m in mics:
            e = next(q for q in self.w_equipos if q.nombre == m)
            grupos.setdefault(tuple(self._w_a(e)["ruido"]), []).append(m)
        for ms in grupos.values():
            l = ln[ms[0]]
            t.insert("", "end", text="Todos" if len(ms) == len(mics) > 1 else ", ".join(ms),
                     values=[f"{a:.1f}" for a in l] + [f"{sti_lote.banda(l):.1f}"])

    def _w_calc_ln(self):
        if not self.w_ls:
            return self.w_print("Falta Ls.")
        K = sti_lote.k_por_equipo([e for e in self.w_equipos if e.nombre])
        eqs, asign, cache, pos = self._w_eqs(), dict(self.w_asign["ruido"]), self.w_cache, self.w_ls["pos"]
        self.w_ln = None
        self.w_gen += 1
        gen = self.w_gen
        self.w_print("Calculando Ln...")

        def listo(ln):
            if gen != self.w_gen:
                return
            self.w_ln = ln
            self._w_mostrar_ln()
            self._w_mostrar_snr()
            self.w_print("Ln lista.")
        self._w_hilo(lambda: sti_lote.ln_posiciones(pos, eqs, asign, K, cache), listo)

    # Paso 3
    def _w_build3(self, pg):
        f2 = ttk.Frame(pg)
        f2.pack(fill="x", padx=8, pady=4)
        self.w_masking_cb = ttk.Checkbutton(f2, text="Enmascaramiento y umbral (IEC 60268-16)", variable=self.w_masking, command=self._w_procesar)
        self.w_masking_cb.pack(side="left", padx=12)
        Tooltip(self.w_masking_cb, "IEC 60268-16 ed. 3.")
        self.w_exportar = ttk.Button(f2, text="Exportar", command=self._w_exportar, state="disabled")
        self.w_exportar.pack(side="left", padx=4)
        self.w_met3 = ttk.Label(pg, foreground="#666")
        self.w_met3.pack(anchor="w", padx=8)
        cols = ("male", "female", "alcons") + tuple(c[:-3] if c.endswith(" Hz") else c.replace(" kHz", "k") for c in self._OCT)
        hdr = tk.Frame(pg, height=22)   # encabezado de primer nivel: STI (Male, Female), ALcons, MTI (125 ... 8k)
        hdr.pack(fill="x", padx=8, pady=(4, 0))
        hdr.pack_propagate(False)
        self.w_tr = self._w_arbol(pg, cols, 14)
        self.w_tr.master.pack_configure(pady=(0, 4))
        for c, txt in zip(cols[:3], ("Male", "Female", "[%]")):
            self.w_tr.heading(c, text=txt)
        grupos = [(ttk.Label(hdr, text=txt, anchor="center", relief="groove"), n) for txt, n in (("STI", 2), ("ALcons", 1), ("MTI", 7))]

        def acomodar(_e=None):
            x, i = int(self.w_tr.column("#0", "width")), 0
            for lb, n in grupos:
                w = sum(int(self.w_tr.column(c, "width")) for c in cols[i:i + n])
                lb.place(x=x, y=0, width=w, height=22)
                x, i = x + w, i + n
        self.w_tr.bind("<Configure>", acomodar, add="+")
        acomodar()
        self.w_hv_datos = {}   # iid -> (mti[7], sti, sd[7] | None) de las filas con gráfico al pasar el mouse
        self.w_tr.bind("<Motion>", lambda e: self._w_hover(self.w_tr, e, "MTI"))
        self.w_tr.bind("<Leave>", lambda _e: self._w_ocultar())

    def _w_mostrar_snr(self):
        """Misma forma que la tabla de ruido: 'Sector' con ruido único, una fila por mic más 'Promedio sector' si son independientes, un grupo por fila si es mixto."""
        t = self.w_tsnr
        t.delete(*t.get_children())
        gr = sti_lote.snr_grupos(self.w_ls["pos"])
        n = sum(len(m) for m, _ in gr)
        f1 = lambda v: [f"{a:.1f}" for a in v]
        for m, v in gr:
            t.insert("", "end", text="Sector" if len(m) == n > 1 else ", ".join(m), values=f1(v))
        if len(gr) > 1 and all(len(m) == 1 for m, _ in gr):
            t.insert("", "end", text="Promedio sector", tags=("res",), values=f1(np.mean([v for _, v in gr], axis=0)))

    def _w_metodo3(self):
        self.w_met3.config(text="STIr (STI revisado, IEC 60268-16 ed. 3), método indirecto a partir de la respuesta al impulso"
                           + (", con enmascaramiento y umbral de audición" if self.w_masking.get() else ""))

    def _w_procesar(self):
        """Calcula el STI si no hay resultados del sector con el mismo enmascaramiento (corre solo al entrar al paso 3 y al tildar la casilla).
        ponytail: recalcula todo; cachear MTF y STI0 por IR si tarda demasiado."""
        x, masking = self.w_ls, self.w_masking.get()
        self._w_metodo3()
        if not (x and self.w_ln) or str(self.w_masking_cb.cget("state")) == "disabled":
            return
        if self.w_out and self.w_out["masking"] == masking:
            return
        self.w_masking_cb.config(state="disabled")
        self.w_exportar.config(state="disabled")
        self.w_print("Calculando STI...")
        prog = lambda m: self.after(0, self.w_print, m)

        def trabajo():
            fs = [f for f in x["filas"] if (f["escenario"], f["equipo"]) in x["pos"]]
            return sti_lote.procesar(fs, x["pos"], None, True, masking, prog)

        def listo(res):
            self.w_masking_cb.config(state="normal")
            if self.w_ls is not x:   # los datos cambiaron mientras calculaba
                return self._w_procesar() if self.w_paso == 2 else None
            self.w_out = dict(sector=x["sector"], res=res, pos=x["pos"], ref=None, masking=masking)
            self._w_mostrar(self.w_out)
            self.w_print("STI calculado.")
            self.w_exportar.config(state="normal")
            if self.w_masking.get() != masking:   # se cambió la casilla mientras calculaba
                self._w_procesar()
        self._w_hilo(trabajo, listo, self.w_masking_cb)

    def _w_mostrar(self, x):
        """Dos bloques: 'Sector X' (con ruido y enmascaramiento) y 'Sin ruido (STI₀)', colapsados. Padre > mic > toma; al final de cada
        padre y de cada mic, las filas 'Media' y 'σ' (σ muestral, ddof=1, de STI y de cada MTI)."""
        t = self.w_tr
        gv = getattr(self, "w_gv", None)
        ruta = []   # fila elegida, para que la ventana del gráfico abierta se actualice
        if gv is not None and gv.winfo_exists() and gv.title().startswith("MTI") and t.selection():
            i = t.selection()[0]
            while i:
                ruta.insert(0, t.item(i, "text"))
                i = t.parent(i)
        t.delete(*t.get_children())
        self.w_hv_datos = {}

        def fila(padre, txt, v, sd=None, graf=True, tag=()):
            i = t.insert(padre, "end", text=txt, tags=tag, open=False, values=[sti_lote.fmt(a) for a in v[:2]] + [f"{v[2]:.1f}".replace(".", ",")]
                         + [sti_lote.fmt(a) for a in v[3:]])
            if graf:
                self.w_hv_datos[i] = (v[3:], v[0], None if sd is None else sd[3:])
            return i

        def cierre(padre, v, sd):
            fila(padre, "Media", v, sd)
            if sd is not None:
                fila(padre, "σ", sd, graf=False)

        for txt, c in ((None, ("sti", "mti")), ("Sin ruido (STI₀)", ("sti0", "mti0"))):
            j = sti_lote.jerarquia(x["res"], *c)
            s, d = next(iter(j.items()))
            p = fila("", txt or f"Sector {s}", d["v"], d["sd"], tag=("res",))
            for m, v, sd, T in d["pos"]:
                pm = fila(p, m, v, sd)
                for r, a in T:
                    fila(pm, r, a)
                cierre(pm, v, sd)
            cierre(p, d["v"], d["sd"])
        i = ""
        for txt in ruta:
            i = next((c for c in t.get_children(i) if t.item(c, "text") == txt), None)
            if i is None:
                return
        if ruta:
            t.selection_set(i)   # dispara _w_seguir, que redibuja la ventana

    def _w_exportar(self):
        x = self.w_out
        if not x:
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile=f"STI_sector_{x['sector']}",
                                            filetypes=[("Excel (*.xlsx)", "*.xlsx"), ("CSV (*.csv)", "*.csv")])
        if ruta:
            self._w_escribir(ruta)

    def _w_escribir(self, ruta):
        x = self.w_out
        try:
            sti_lote.exportar_sector(x["res"], x["sector"], x["pos"], x["ref"], ruta)
        except OSError as err:  # p. ej. el archivo abierto en Excel
            return self.w_print(f"No se pudo guardar: {err}")
        self.w_print(f"Guardado: {ruta}")

    def _pick_sti_file(self, var, title):
        p = filedialog.askopenfilename(title=title, filetypes=[("WAV", "*.wav")])
        if p:
            var.set(p)

    # ---------------- Tab: TR ----------------

    def _build_tab_tr(self, root):
        self.tr_ir_path = tk.StringVar()
        self.tr_bands = tk.StringVar(value="1/3")
        self.tr_fmin = tk.StringVar(value="100")
        self.tr_fmax = tk.StringVar(value="12000")
        self.tr_noise_correction = tk.BooleanVar(value=True)

        pad = {"padx": 8, "pady": 4}

        f1 = ttk.Frame(root)
        f1.pack(fill="x", **pad)
        ttk.Button(f1, text="Elegir IR...", command=lambda: self._pick_sti_file(
            self.tr_ir_path, "Respuesta al impulso (IR)")).pack(side="left")
        ttk.Label(f1, textvariable=self.tr_ir_path).pack(side="left", padx=6)

        f2 = ttk.Frame(root)
        f2.pack(fill="x", **pad)
        ttk.Label(f2, text="Bandas:").pack(side="left")
        ttk.Combobox(f2, textvariable=self.tr_bands, values=["1/1", "1/3"],
                     width=6, state="readonly").pack(side="left", padx=4)
        ttk.Label(f2, text="fmin (Hz):").pack(side="left", padx=(12, 0))
        ttk.Entry(f2, textvariable=self.tr_fmin, width=6).pack(side="left", padx=4)
        ttk.Label(f2, text="fmax (Hz):").pack(side="left", padx=(12, 0))
        ttk.Entry(f2, textvariable=self.tr_fmax, width=6).pack(side="left", padx=4)
        ttk.Checkbutton(f2, text="Corrección de ruido", variable=self.tr_noise_correction).pack(side="left", padx=(12, 0))

        self.tr_run_btn = ttk.Button(root, text="Calcular TR", command=self.run_tr)
        self.tr_run_btn.pack(pady=8)

        f3 = ttk.Frame(root)
        f3.pack(fill="x", **pad)
        ttk.Label(f3, text="Ver banda:").pack(side="left")
        self.tr_band_select = ttk.Combobox(f3, textvariable=self._ultimo_tr_band_selected,
                                           values=[], width=10, state="readonly")
        self.tr_band_select.pack(side="left", padx=4)
        self.tr_band_select.bind("<<ComboboxSelected>>", lambda e: self.update_tr_plot())

        self.tr_log = tk.Text(root, height=10)
        self.tr_log.pack(fill="x", **pad)

        self.tr_fig = plt.Figure(figsize=(6, 3), dpi=100)
        self.tr_ax = self.tr_fig.add_subplot(111)
        self.tr_canvas = FigureCanvasTkAgg(self.tr_fig, master=root)
        self.tr_canvas.get_tk_widget().pack(fill="both", expand=True, **pad)

    def tr_print(self, msg):
        self.tr_log.insert("end", msg + "\n")
        self.tr_log.see("end")

    def run_tr(self):
        if not self.tr_ir_path.get():
            self.tr_print("Falta elegir la IR.")
            return
        try:
            fmin = float(self.tr_fmin.get())
            fmax = float(self.tr_fmax.get())
        except ValueError:
            self.tr_print("fmin / fmax invalidos.")
            return
        self.tr_run_btn.config(state="disabled")
        self.tr_log.delete("1.0", "end")
        threading.Thread(target=self.process_tr, args=(fmin, fmax), daemon=True).start()

    def process_tr(self, fmin, fmax):
        try:
            ir, sr = sf.read(self.tr_ir_path.get(), always_2d=False)
            resultados = calcular_tr(
                to_mono(ir), sr,
                bands=self.tr_bands.get(),
                fmin=fmin, fmax=fmax,
                noise_correction=self.tr_noise_correction.get(),
            )
        except Exception as e:
            self.after(0, self.tr_print, f"Error: {e}")
            self.after(0, lambda: self.tr_run_btn.config(state="normal"))
            return

        self._ultimo_tr = resultados
        self._ultimo_tr_bands = self.tr_bands.get()
        band_keys = [str(f_nom) for f_nom in sorted(resultados)]
        self.after(0, lambda: self.tr_band_select.configure(values=band_keys))
        self.after(0, lambda: self._ultimo_tr_band_selected.set(band_keys[0] if band_keys else ""))

        self.after(0, self.update_tr_plot)
        self.after(0, self.tr_print,
                   f"Corrección de ruido: {'ON' if self.tr_noise_correction.get() else 'OFF'}")
        self.after(0, self.tr_print,
                   f"{'Banda (Hz)':>10}  {'EDT (s)':>8}  {'T20 (s)':>8}  {'T30 (s)':>8}  {'Ruido':>8}  {'Cross (s)':>9}")
        for f_nom in sorted(resultados):
            r = resultados[f_nom]
            self.after(0, self.tr_print,
                       f"{f_nom:>10}  {r['EDT']:>8.2f}  {r['T20']:>8.2f}  {r['T30']:>8.2f}  "
                       f"{r['Noise_dB']:>6.1f}dB  {r['t_cross_s']:>9.2f}")
        self.after(0, lambda: self.tr_run_btn.config(state="normal"))

    def update_tr_plot(self):
        selected = self._ultimo_tr_band_selected.get()
        if not self._ultimo_tr or not selected:
            return
        try:
            band = float(selected)
        except ValueError:
            return
        if band not in self._ultimo_tr:
            return
        result = self._ultimo_tr[band]
        curve = result.get("curve", {})
        sch = result.get("schroeder", {})

        t = sch.get("t", np.array([]))
        l_db_abs = sch.get("l_db_abs", np.array([]))
        noise_db = sch.get("noise_db", float("nan"))
        t_cross = sch.get("t_cross_s", float("nan"))
        t20_t = sch.get("t20_fit_t", np.array([]))
        t20_y = sch.get("t20_fit_y", np.array([]))

        plot_t = curve.get("t", np.array([]))
        raw_db = curve.get("raw_db", np.array([]))
        smooth_db = curve.get("smooth_db", [])
        labels = curve.get("labels", [])

        self.tr_ax.clear()
        if plot_t.size > 0:
            self.tr_ax.plot(plot_t, raw_db, color="blue", linewidth=0.8, label="E(t) envelope (dBFS)")
            for y, label in zip(smooth_db, labels):
                self.tr_ax.plot(plot_t, y, linewidth=1.5, label=label)

        if t.size > 0:
            self.tr_ax.plot(t, l_db_abs, color="black", linewidth=2, label="Schroeder L(t) (dBFS)")
        if t20_t.size > 0:
            self.tr_ax.plot(t20_t, t20_y, color="orange", linestyle="--", linewidth=2, label="T20 fit")
        if np.isfinite(t_cross) and t.size > 0:
            y_cross = np.interp(t_cross, t, l_db_abs)
            self.tr_ax.axvline(t_cross, color="red", linestyle=":", linewidth=1.5, label="t_cross (ruido)")
            self.tr_ax.scatter([t_cross], [y_cross], color="red", s=40)
            self.tr_ax.text(t_cross, y_cross - 5, f"t_c={t_cross:.3f}s", color="red",
                            ha="center", va="top", fontsize=8, bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"})

        if np.isfinite(noise_db) and t.size > 0:
            self.tr_ax.axhline(noise_db, color="magenta", linestyle="-.", linewidth=1.5, label="Noise floor (dBFS)")
            self.tr_ax.text(0.02 * max(t[-1], 1.0), noise_db + 2,
                            f"Noise={noise_db:.1f} dBFS", color="magenta",
                            ha="left", va="bottom", fontsize=8, bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"})

        self.tr_ax.set_xlabel("Time [s]")
        self.tr_ax.set_ylabel("Level [dB]")
        self.tr_ax.set_title(f"Banda {selected} Hz")
        self.tr_ax.set_ylim(-120, 5)
        self.tr_ax.grid(True, linestyle="--", alpha=0.4)
        self.tr_ax.legend(loc="upper right", fontsize=7)
        self.tr_canvas.draw()

    # ---------------- Tab: Validación ----------------

    def _build_tab_val(self, root):
        self.val_txt_path = tk.StringVar()

        pad = {"padx": 8, "pady": 4}

        f1 = ttk.Frame(root)
        f1.pack(fill="x", **pad)
        ttk.Button(f1, text="Cargar TXT Aurora...", command=self._pick_val_txt).pack(side="left")
        ttk.Label(f1, textvariable=self.val_txt_path).pack(side="left", padx=6)

        ttk.Label(root, text="Compara contra el ultimo TR calculado en la pestaña TR (EDT/T20/T30).",
                  foreground="#666").pack(anchor="w", padx=8)
        ttk.Label(root, text="JND ISO 3382-1: EDT/T20/T30 = 5% relativo.", foreground="#666").pack(anchor="w", padx=8)

        self.val_run_btn = ttk.Button(root, text="Comparar", command=self.run_val)
        self.val_run_btn.pack(pady=8)

        self.val_log = tk.Text(root, height=20, font=("Courier New", 9))
        self.val_log.pack(fill="both", expand=True, **pad)
        self.val_log.tag_configure("ok", background="#c8e6c9")
        self.val_log.tag_configure("bad", background="#ffcdd2")
        self.val_log.tag_configure("na", background="#f0f0f0")

    def _pick_val_txt(self):
        p = filedialog.askopenfilename(title="TXT de Aurora", filetypes=[("Texto", "*.txt")])
        if p:
            self.val_txt_path.set(p)

    def run_val(self):
        self.val_log.delete("1.0", "end")
        if not self._ultimo_tr:
            self.val_log.insert("end", "Primero calcula TR en la pestana TR.\n")
            return
        if not self.val_txt_path.get():
            self.val_log.insert("end", "Falta elegir el TXT de Aurora.\n")
            return
        try:
            aurora = parse_aurora_txt(self.val_txt_path.get())
        except Exception as e:
            self.val_log.insert("end", f"Error leyendo TXT: {e}\n")
            return

        filas = comparar_jnd(self._ultimo_tr, aurora)
        self.val_log.insert("end", f"Bandas: {self._ultimo_tr_bands}\n\n")
        self.val_log.insert("end", f"{'Banda (Hz)':>10}  {'EDT':>13}  {'T20':>13}  {'T30':>13}\n")
        for f_nom in sorted(filas):
            fila = filas[f_nom]
            self.val_log.insert("end", f"{f_nom:>10}  ")
            for p in ("EDT", "T20", "T30"):
                d = fila[p]
                if d["ok"] is None:
                    self.val_log.insert("end", f"{'--':>13}  ", "na")
                else:
                    self.val_log.insert("end", f"{d['diff_pct']:>+11.1f}%  ", "ok" if d["ok"] else "bad")
            self.val_log.insert("end", "\n")


if __name__ == "__main__":
    App().mainloop()
