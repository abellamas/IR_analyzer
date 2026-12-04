"""Logica del wizard de STI (sin tkinter), al estilo del modulo STI de Aurora: un unico espectro de senal Ls y de ruido Ln
por octava, aplicado a todas las IR.

Pasos: 1) equipos y calibracion (K por equipo), 2) senal -> Ls, 3) ruido de fondo -> Ln, 4) STI de cada IR.
Uso sin GUI:  python sti_lote.py [carpeta_salida]   (rutas por defecto del TP4)
"""
import csv
from dataclasses import dataclass, field
import glob
import os
import re
import sys
import time

import numpy as np
import soundfile as sf
from openpyxl import Workbook

from compute_ir import to_mono
from compute_sti import BANDAS_OCTAVA as B, alcons, calcular_STI_desde_ir, sti_desde_mtf, sti_female
from niveles import medir_tono, niveles_octava, niveles_sweep

BASE = r"C:\Users\abell\Documents\UNTREF\2026 1C\IMA\TP4 - STI\mediciones"
G = os.path.join(BASE, "01_Grabaciones")
DEF_SWEEPS = sorted(glob.glob(os.path.join(G, "sector *")))  # carpetas con los sweeps grabados
DEF_SENAL = os.path.join(G, "señal dia 2")
DEF_FONDO = os.path.join(G, "fondo dia 2")
DEF_IR = os.path.join(BASE, "02_IR_procesadas")
DEF_CAL = os.path.join(G, "ruido de fondo carrera dia 2")
DEF_DIA2 = os.path.join(G, "señal y ruido de fondo dia 2")  # 8 audios por zona/equipo + tonos (03/12/2026)
RES = os.path.join(os.path.dirname(BASE), "resultados")
CODIGO_ABEL = os.path.join(os.path.dirname(BASE), "code", "codigo_abel")
POS_CSV = os.path.join(os.path.dirname(BASE), "planos", "posiciones_mics.csv")
ESC_MAX = 15  # el recorrido de las gradas llego aprox. hasta el escalon 15 (descanso, grande y balcon quedan afuera)
SIN_ASIGNAR = "Sin asignar"
PISO_E = 1e-3  # piso de energia (-30 dB) al restar el fondo, como svan_senal_fondo.py
_RE_MED = re.compile(r"^med_sector_(\w+?)_toma_(\d+)_mic_(\d+)(?:_IR\w*)?\.wav$", re.I)


def natural(p):
    """Clave de orden natural por nombre de archivo (toma 2 antes que toma 10)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(p))]


def listar(carpeta, patron="*"):
    """Archivos WAV de una carpeta (no recursivo), ordenados."""
    return sorted((p for p in glob.glob(os.path.join(carpeta, patron)) if p.lower().endswith(".wav")), key=natural)


def listar_ir(carpeta):
    return sorted(glob.glob(os.path.join(carpeta, "**", "*_IR*.wav"), recursive=True))


# ---------------- Paso 1: equipos y calibracion ----------------

@dataclass
class Equipo:
    """Equipo de medicion con su tono de calibracion. K = ref - L (ref: nivel del calibrador, 94 dB SPL)."""
    nombre: str
    tono: str = ""
    L: float = None    # nivel del tono [dBFS]
    ref: float = 94.0  # nivel del calibrador [dB SPL]
    sd: float = None   # desvio entre ventanas del tono [dB]
    uso: set = field(default_factory=lambda: {"IR"})  # roles: "IR", "Señal", "Ruido" (la GUI nueva no los usa)
    pond_a: bool = False  # la grabacion del equipo viene con ponderacion A: se deshace con fir_inversa_a antes de medir

    @property
    def K(self):
        return None if self.L is None else self.ref - self.L


USOS = ["IR", "Señal", "Ruido", "Señal + Ruido", "IR + Ruido", "IR + Señal + Ruido"]


def uso_set(etiqueta):
    return {r.strip() for r in etiqueta.split("+")}


def uso_etiqueta(uso):
    return " + ".join(r for r in ("IR", "Señal", "Ruido") if r in uso)


def tiene_rol(equipos, nombre, rol):
    return any(e.nombre == nombre and rol in e.uso for e in equipos)


def equipos_defecto():
    """mic_1..mic_11 (dia 1), svan y ecm8000 (grabadores del dia 2), con sus tonos del TP4. El nombre es la etiqueta que se busca en los archivos."""
    eq = [Equipo(f"mic_{n}", os.path.join(G, "calibracion mics", f"calibracion_mic_{n}.wav"), uso={"IR", "Ruido"})
          for n in range(1, 12)]
    return eq + [Equipo("svan", os.path.join(G, "calibracion mics", "svan_tono_calibracion.WAV"), uso={"Señal", "Ruido"}),
                 Equipo("ecm8000",
                        os.path.join(G, "calibracion mics", "ecm8000_tono_calibracion.wav"),
                        uso={"Señal", "Ruido"})]


def equipo_de(archivo):
    """Etiqueta del equipo segun el nombre del archivo: svan*, ruido_de_fondo_post_carrera* / ecm8000*, *mic_M*. None si no coincide."""
    n = os.path.basename(archivo).lower()
    if n.startswith("svan"):
        return "svan"
    if n.startswith(("ruido_de_fondo_post_carrera", "ecm8000")):
        return "ecm8000"
    m = re.search(r"mic_(\d+)(?!\d)", n)
    return f"mic_{m.group(1)}" if m else None


def medir_equipos(equipos):
    """Mide el tono de cada equipo que tenga uno y completa L y sd (K = ref - L). Devuelve la lista."""
    for e in equipos:
        if e.tono:
            d = medir_tono(e.tono)
            e.L, e.sd = d["L"], d["sd"]
    return equipos


def k_por_equipo(equipos):
    return {e.nombre: e.K for e in equipos if e.K is not None}


def k_de(archivo, K):
    n = equipo_de(archivo)
    if n not in K:
        raise KeyError(f"Sin equipo/K para {os.path.basename(archivo)} (equipo {n}): definirlo en el paso 1")
    return n


# ---------------- Pasos 2 y 3: Ls y Ln ----------------

def filtro_inverso_a(sr):
    """FIR que deshace la ponderacion A (fir_inversa_a de codigo_abel/svan_sin_A.py)."""
    if CODIGO_ABEL not in sys.path:
        sys.path.append(CODIGO_ABEL)
    from svan_sin_A import fir_inversa_a
    return fir_inversa_a(sr)


def niveles_grupo(items, K, pond_a=()):
    """items: [(ruta, equipo)]; equipo None -> equipo_de(ruta). Devuelve dict(filas=[(nombre, fuente, v[8], dur)], media[8], sd[8]).
    v = 7 octavas 125 Hz - 8 kHz + LeqA, en dB SPL (Leq + K). media: energetica ponderada por duracion
    (= Leq de todos los audios juntos); sd: desvio entre archivos (ddof=1). pond_a: nombres de equipos con grabacion ponderada A."""
    filas = []
    for p, f in items:
        f = f or k_de(p, K)
        oct_, la, _, dur = niveles_octava(p, filtro_inverso_a if f in pond_a else None)
        filas.append((os.path.basename(p), f, np.array(oct_ + [la]) + K[f], dur))
    V, w = np.array([r[2] for r in filas]), np.array([r[3] for r in filas])
    media = 10 * np.log10(np.sum(w[:, None] * 10 ** (V / 10), axis=0) / w.sum())
    sd = V.std(axis=0, ddof=1) if len(V) > 1 else np.zeros(V.shape[1])
    por_eq = {}
    for _, f, v, d in filas:
        por_eq.setdefault(f, []).append((v, d))
    por_eq = {f: (10 * np.log10(sum(d * 10 ** (v / 10) for v, d in L) / sum(d for _, d in L)), sum(d for _, d in L))
              for f, L in por_eq.items()}  # equipo -> (media energetica ponderada por duracion [8], duracion total)
    return dict(filas=filas, media=media, sd=sd, por_equipo=por_eq)


def restar_fondo(ls, ln):
    """Ls neto = 10log(10^(Ls/10) - 10^(Ln/10)), con piso de 1e-3 en energia."""
    return 10 * np.log10(np.maximum(10 ** (np.asarray(ls) / 10) - 10 ** (np.asarray(ln) / 10), PISO_E))


# ---------------- Paso 4: STI por IR ----------------

def parsear_nombre(path):
    """med_sector_<X>_toma_<N>_mic_<M>[_IR].wav -> dict(escenario=X, toma=N, equipo='mic_M', es_ir); None si no coincide."""
    m = _RE_MED.match(os.path.basename(path))
    if not m:
        return None
    return dict(escenario=m.group(1), toma=m.group(2), equipo=f"mic_{m.group(3)}",
                es_ir=bool(re.search(r"_IR\w*\.wav$", path, re.I)))


def listar_sweeps(carpetas):
    """Sweeps grabados (med_sector_*_mic_*.wav sin _IR) de una o varias carpetas (recursivo), ordenados."""
    carpetas = [carpetas] if isinstance(carpetas, str) else carpetas
    return sorted(p for c in carpetas for p in glob.glob(os.path.join(c, "**", "med_sector_*_mic_*.wav"), recursive=True)
                  if not (parsear_nombre(p) or {}).get("es_ir", False) and "_IR" not in os.path.basename(p))


def emparejar(irs, sweeps):
    """Una fila por medicion: dict(escenario, toma, equipo, ir, sweep), emparejando IR y sweep por (escenario, toma, mic).
    Los archivos cuyo nombre no coincide quedan con los campos vacios (el usuario los completa)."""
    filas, claves = [], {}
    for tipo, ps in (("ir", irs), ("sweep", sweeps)):
        for p in ps:
            d = parsear_nombre(p)
            k = (d["escenario"].lower(), d["toma"], d["equipo"]) if d else ("", "", p)
            if k not in claves:
                claves[k] = dict(escenario=d["escenario"] if d else "", toma=d["toma"] if d else "",
                                 equipo=d["equipo"] if d else "", ir=None, sweep=None)
                filas.append(claves[k])
            claves[k][tipo] = p
    return sorted(filas, key=lambda f: (f["escenario"].lower(), int(f["toma"] or 0), natural(f["equipo"])))


def resumen_mediciones(filas):
    """(texto) cantidad por escenario y faltantes (IR sin sweep / sweep sin IR / sin identificar)."""
    c = {}
    for f in filas:
        c[f["escenario"] or "?"] = c.get(f["escenario"] or "?", 0) + 1
    return ("Mediciones por escenario: " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items()))
            + f" | IR sin sweep: {sum(1 for f in filas if f['ir'] and not f['sweep'])}"
            + f" | sweep sin IR: {sum(1 for f in filas if f['sweep'] and not f['ir'])}"
            + f" | sin identificar: {sum(1 for f in filas if not (f['escenario'] and f['toma'] and f['equipo']))}")


def completas(filas):
    return [f for f in filas if f["ir"] and f["sweep"] and f["escenario"] and f["equipo"]]


def lotes(filas):
    """{nombre_lote: [mediciones]}: lote = escenario; las filas sin escenario van a 'Sin asignar'."""
    d = {}
    for f in filas:
        d.setdefault(f["escenario"] or SIN_ASIGNAR, []).append(f)
    return d


def agregar_archivos(filas, paths, lote):
    """Agrega archivos (IR y/o sweeps) al lote: completa la medicion del lote con igual toma y equipo si le falta ese
    archivo; si no, crea una fila nueva. Los nombres no reconocidos quedan con toma/equipo vacios."""
    for p in paths:
        d = parsear_nombre(p)
        tipo = "ir" if (d["es_ir"] if d else "_IR" in os.path.basename(p)) else "sweep"
        f = next((f for f in filas if d and f["escenario"] == lote and (f["toma"], f["equipo"]) == (d["toma"], d["equipo"])
                  and not f[tipo]), None)
        if f is None:
            f = dict(escenario=lote, toma=d["toma"] if d else "", equipo=d["equipo"] if d else "", ir=None, sweep=None)
            filas.append(f)
        f[tipo] = p


def ls_por_posicion(filas, K, ls_dia2, ajustar=True, progreso=print):
    """Ls(P, k) = Ls_dia2(k) + [Lsweep(P, k) - Lsweep_ref(k)], con P = (escenario, equipo).
    Lsweep(P): media energetica de las tomas de P (Leq por octava del tramo con sweep + K del equipo).
    Lsweep_ref: media energetica de las Lsweep(P) de TODAS las posiciones (cada posicion pesa igual): el SVAN del
    dia 2 recorrio en forma continua las cuatro zonas, asi que su nivel es el promedio espacial de toda el area.
    Devuelve (ref [7], {P: dict(lsweep, corr, ls, n, equipo)}). ajustar=False deja Ls = Ls_dia2 (solo para verificar)."""
    niv = {}
    for f in filas:
        if f["equipo"] not in K:
            raise KeyError(f"No hay K para '{f['equipo']}': cargar su calibracion en el paso 1")
        niv.setdefault((f["escenario"], f["equipo"]), []).append(np.array(niveles_sweep(f["sweep"])) + K[f["equipo"]])
        progreso(f"sweep {os.path.basename(f['sweep'])}")
    em = lambda V: 10 * np.log10(np.mean(10 ** (np.array(V) / 10), axis=0))
    ref = em([em(V) for V in niv.values()])
    out = {}
    for P, V in sorted(niv.items()):
        lsw = em(V)
        corr = lsw - ref if ajustar else np.zeros(7)
        out[P] = dict(lsweep=lsw, corr=corr, ls=np.asarray(ls_dia2[:7]) + corr, n=len(V), equipo=P[1])
    return ref, out


def _emedia(V):
    return 10 * np.log10(np.mean(10 ** (np.array(V) / 10), axis=0))


def ajustes(lsweep, refs):
    """lsweep: {P: Lsweep[7]}; refs: claves P que definen la referencia. Devuelve (ref[7], {P: Lsweep(P) - ref}).
    ref = media energetica de Lsweep de las posiciones de refs (cada una pesa igual)."""
    ref = _emedia([lsweep[P] for P in refs])
    return ref, {P: v - ref for P, v in lsweep.items()}


def posiciones_ref(csv_pos=POS_CSV, esc_max=ESC_MAX):
    """Posiciones (escenario, 'mic_n') que entran en la referencia del ajuste: gradas A, B y C con escalon 1 a esc_max
    (segun posiciones_mics.csv; descanso, grande y balcon quedan afuera) y planta (escenario 'frontal') M1 a M8."""
    if not os.path.isfile(csv_pos):
        return set()  # fuera del TP4 no hay plano de posiciones
    with open(csv_pos, encoding="utf-8") as fh:
        rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    out = set()
    for r in rows:
        s, m, e = r["sector"], int(r["mic"]), r["escalon"].strip()
        if (s == "frontal" and m <= 8) or (s != "frontal" and e.isdigit() and int(e) <= esc_max):
            out.add((s.lower(), f"mic_{m}"))
    return out


SECTORES = ["A", "B", "C", "frontal"]
# audio de señal/ruido por sector y equipo (nombre: <señal|ruido>_sector_<...>_<equipo>.wav); B y C comparten el del ECM8000
_AUDIO = {"A": "A", "B": "B_C", "C": "B_C", "frontal": "frontal"}
ECM = "ecm8000"
SVAN = "svan"


def niveles_dia2(K, carpeta=DEF_DIA2):
    """Nivel por octava (7, dB SPL) de los 8 audios del dia 2: {(clave, equipo, 'senal'|'ruido'): [7]}, con clave 'A', 'B_C' o
    'frontal'. SVAN con K del tono (109,00, audio sin ponderacion A); ECM8000 con K del grabador."""
    out = {}
    for clave, eqs in (("A", [(SVAN, "svan")]), ("B_C", [(ECM, "ecm8000")]), ("frontal", [(SVAN, "svan"), (ECM, "ecm8000")])):
        for eq, suf in eqs:
            for t, pre in (("senal", "señal"), ("ruido", "ruido")):
                p = os.path.join(carpeta, f"{pre}_sector_{clave}_{suf}.wav")
                out[(clave, eq, t)] = np.array(niveles_octava(p)[0]) + K[eq]
    return out


def banda(v):
    """Nivel de banda: suma energetica de las 7 octavas."""
    return float(10 * np.log10(np.sum(10 ** (np.asarray(v)[:7] / 10))))


def espectros_sector(niv, sector):
    """(Ls[7], Ln[7], equipo) del sector. Frontal: media energetica de SVAN y ECM8000 (siempre, sin umbral; la diferencia entre ambos
    se informa aparte). Los otros sectores usan su unico equipo."""
    c = _AUDIO[sector]
    if c != "frontal":
        eq = SVAN if c == "A" else ECM
        return niv[(c, eq, "senal")], niv[(c, eq, "ruido")], eq
    return (_emedia([niv[(c, q, "senal")] for q in (SVAN, ECM)]),
            _emedia([niv[(c, q, "ruido")] for q in (SVAN, ECM)]), "SVAN + ECM8000")


def ls_sector(filas, K, ls, ln, refs, progreso=print, lev=niveles_sweep):
    """Unidad del calculo: un sector. filas: mediciones del sector; ls, ln: espectros del sector [7, dB SPL]; refs: posiciones
    (escenario, 'mic_n') que definen la referencia (None = todas las del sector, criterio por defecto). Ls(P,k) = ls(k) + [Lsweep(P,k) - media energetica de Lsweep de refs];
    Ln(P) = ln. Devuelve (ref[7], {P: dict(lsweep, corr, ls, ln, n, equipo, en_ref)}), compatible con procesar."""
    niv = {}
    for f in filas:
        if f["equipo"] not in K:
            raise KeyError(f"No hay K para '{f['equipo']}': cargar su calibracion en el paso 1")
        niv.setdefault((f["escenario"], f["equipo"]), []).append(np.array(lev(f["sweep"])) + K[f["equipo"]])
        progreso(f"sweep {os.path.basename(f['sweep'])}")
    lsw = {P: _emedia(V) for P, V in niv.items()}
    en = lambda P: refs is None or (P[0].lower(), P[1]) in refs
    ref, corr = ajustes(lsw, [P for P in lsw if en(P)])
    return ref, {P: dict(lsweep=lsw[P], corr=corr[P], ls=np.asarray(ls[:7]) + corr[P], ln=np.asarray(ln[:7]), n=len(niv[P]),
                         equipo=P[1], en_ref=en(P)) for P in lsw}


def ls_por_sector(filas, K, niv, refs=None, progreso=print):
    """Llama ls_sector una vez por sector (A, B, C y frontal, independientes). Devuelve ({sector: ref[7]}, {P: ...}, {sector: equipo})."""
    ref_s, pos, eq = {}, {}, {}
    for s in SECTORES:
        fs = [f for f in filas if f["escenario"].lower() == s.lower()]
        if not fs:
            continue
        ls, ln, eq[s] = espectros_sector(niv, s)
        ref_s[s], d = ls_sector(fs, K, ls, ln, refs, progreso)
        pos.update(d)
    return ref_s, pos, eq


def sectores_disponibles():
    """Sectores segun las carpetas 'sector X' de los sweeps grabados (A, B, C, Frontal)."""
    return [os.path.basename(c)[len("sector "):] for c in DEF_SWEEPS]


def filas_sector(sector, ir_dir=None, sweeps_dir=None):
    """Mediciones (IR + sweep emparejados) del sector, de las carpetas 'sector X' por defecto del dia 1."""
    ir_dir = ir_dir or os.path.join(DEF_IR, f"sector {sector}")
    sweeps_dir = sweeps_dir or os.path.join(G, f"sector {sector}")
    return [f for f in emparejar(listar_ir(ir_dir), listar_sweeps(sweeps_dir)) if f["escenario"].lower() == sector.lower()]


def escalones(sector, csv_pos=POS_CSV):
    """{'mic_n': escalon (texto de posiciones_mics.csv)} del sector."""
    if not os.path.isfile(csv_pos):
        return {}
    with open(csv_pos, encoding="utf-8") as fh:
        return {f"mic_{r['mic']}": r["escalon"].strip() for r in csv.DictReader(l for l in fh if not l.startswith("#"))
                if r["sector"].lower() == sector.lower()}


def procesar_sector(sector, filas, K, ls, ln, refs, ajustar=True, masking=True, progreso=print):
    """Un sector completo, como el paso 5 de la GUI. ls, ln: [7] dB SPL del sector; refs: posiciones de referencia (None = todas las del sector).
    ajustar=False deja Ls(P) = ls para todas las posiciones. Devuelve (ref[7] | None, {P: dict(lsweep, corr, ls, ln, n, equipo, en_ref)}, res)."""
    fs = [f for f in filas if f["escenario"].lower() == sector.lower() and f["ir"] and f["sweep"]]
    if ajustar:
        ref, pos = ls_sector(fs, K, ls, ln, refs, progreso)
    else:
        ref = None
        pos = {(f["escenario"], f["equipo"]): dict(lsweep=None, corr=np.zeros(7), ls=np.asarray(ls[:7]), ln=np.asarray(ln[:7]),
                                                   n=1, equipo=f["equipo"], en_ref=False) for f in fs}
    return ref, pos, procesar(fs, pos, None, True, masking, progreso)


def procesar(filas, ls_pos, ln, truncate=True, masking=True, progreso=print):
    """Una dict por medicion: sector, toma, mic (equipo), sti0 (sin ruido ni masking), sti (con Ls(P)/Ln), alcons, mti (con ruido), mti0 (sin ruido), snr, ls.
    ls_pos: de ls_por_posicion o ls_por_zona (si la posicion trae 'ln', se usa en lugar de ln); ln: 7 valores dB SPL (125 Hz - 8 kHz)."""
    res = []
    for n, f in enumerate(filas, 1):
        ir, sr = sf.read(f["ir"], always_2d=False)
        d = ls_pos[(f["escenario"], f["equipo"])]
        ls, ln_p = d["ls"], d.get("ln", ln)
        sti, mti, det = calcular_STI_desde_ir(to_mono(ir), sr, None, None, None, None, truncate=truncate,
                                              ls_spl=list(ls), ln_spl=list(ln_p), masking=masking)
        sti0, mti0 = sti_desde_mtf({fc: det[fc]["mtf"] for fc in B}, {fc: 100.0 for fc in B})  # misma IR recortada, sin ruido
        res.append(dict(ir=os.path.basename(f["ir"]), sector=f["escenario"], toma=f["toma"], mic=f["equipo"], sti0=sti0, sti0_f=sti_female(mti0), sti_f=sti_female(mti),
                        sti=sti, equipo=f["equipo"], alcons=float(alcons(sti)), mti=mti, mti0=mti0,
                        snr={fc: det[fc]["snr_medido"] for fc in B}, ls=ls))
        progreso(f"[{n}/{len(filas)}] {os.path.basename(f['ir'])}")
    return res


def _g(res, clave):
    g = {}
    for r in res:
        g.setdefault(clave(r), []).append(r)
    return g


def por_posicion(res):
    """[(sector, mic, n tomas, STI_0 medio, STI medio)] promediando las tomas de cada sector+mic."""
    return [(s, m, len(v), float(np.mean([r["sti0"] for r in v])), float(np.mean([r["sti"] for r in v])))
            for (s, m), v in sorted(_g(res, lambda r: (r["sector"], r["mic"])).items())]


def por_sector(res):
    """[(sector, n, STI_0 medio, desvio, STI medio, desvio)] sobre todas las IR del sector (ddof=1)."""
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    out = []
    for s, v in sorted(_g(res, lambda r: r["sector"]).items()):
        a, b = [r["sti0"] for r in v], [r["sti"] for r in v]
        out.append((s, len(v), float(np.mean(a)), sd(a), float(np.mean(b)), sd(b)))
    return out


_COLS_V = [f"MTI {b}" for b in B] + ["STI_male", "STI_female", "STI_N_male", "STI_N_female", "ALcons [%]"]


def _vec(r):
    """Vector de una toma: 7 MTI (escenario con ruido) + STI_0 (sin ruido) + STI_male + STI_female + ALcons [%]."""
    return np.array([r["mti"][b] for b in B] + [r["sti0"], r["sti0_f"], r["sti"], r["sti_f"], r["alcons"]])


def _sd(M):
    """Desvio (ddof=1) por columna; None si hay una sola fila."""
    return M.std(axis=0, ddof=1) if len(M) > 1 else None


def tabla_resultados(res):
    """{sector: dict(pos=[(mic, [(toma, vec)], media, sd)], media, sd)}. Media/desvio del sector: entre las medias de posicion.
    La media de cada posicion es aritmetica sobre sus tomas (repeticiones en el mismo lugar)."""
    out = {}
    for s, vs in sorted(_g(res, lambda r: r["sector"]).items()):
        pos = []
        for m, v in sorted(_g(vs, lambda r: r["mic"]).items(), key=lambda x: natural(x[0])):
            tomas = sorted(((r["toma"], _vec(r)) for r in v), key=lambda x: natural(x[0]))
            M = np.array([t[1] for t in tomas])
            pos.append((m, tomas, M.mean(axis=0), _sd(M)))
        P = np.array([p[2] for p in pos])
        out[s] = dict(pos=pos, media=P.mean(axis=0), sd=_sd(P))
    return out


def jerarquia(res, sti="sti", mti="mti"):
    """Vista del paso 3: {sector: dict(v, sd, pos=[(mic, v, sd, [(rotulo, v)])])}.
    sti/mti: 'sti'/'mti' (con ruido) o 'sti0'/'mti0' (sin ruido); el female sale de r[sti + '_f'] y ALcons de alcons(r[sti]).
    v: array [10] = [STI male, STI female, ALcons %, MTI 125 ... 8k]. Media aritmetica; el sector promedia las posiciones y cada
    posicion sus tomas. sd: desvio muestral (ddof=1) de las 10 columnas, None con un solo elemento."""
    vec = lambda r: np.array([r[sti], r[sti + "_f"], alcons(r[sti])] + [r[mti][b] for b in B])
    sd = lambda M: M.std(axis=0, ddof=1) if len(M) > 1 else None
    out = {}
    for s, vs in sorted(_g(res, lambda r: r["sector"]).items()):
        pos = []
        for m, v in sorted(_g(vs, lambda r: r["mic"]).items(), key=lambda x: natural(x[0])):
            v = sorted(v, key=lambda r: natural(r["toma"]))
            T = [(f"Toma {r['toma']}" if r["toma"] else f"IR {i}", vec(r)) for i, r in enumerate(v, 1)]
            M = np.array([t[1] for t in T])
            pos.append((m, M.mean(axis=0), sd(M), T))
        P = np.array([p[1] for p in pos])
        out[s] = dict(v=P.mean(axis=0), sd=sd(P), pos=pos)
    return out


def fmt(x):
    """3 decimales con coma; '—' si no hay valor."""
    return "—" if x is None else f"{x:.3f}".replace(".", ",")


# ---------------- Salidas ----------------

_CAB_CSV = (["scenario", "take", "mic", "ir", "STI_male", "STI_female", "STI_N_male", "STI_N_female", "ALcons"]
            + [f"MTI_{b}" for b in B] + [f"Ls_{b}" for b in B])


def _fila_csv(r):
    return ([r["sector"], r["toma"], r["mic"], r["ir"], round(r["sti0"], 4), round(r["sti0_f"], 4),
             round(r["sti"], 4), round(r["sti_f"], 4), round(r["alcons"], 2)] + [round(r["mti"][b], 4) for b in B]
            + [round(float(x), 1) for x in r["ls"]])


def escribir_csv(res, ruta):
    """Una fila por IR. Coma separadora, punto decimal."""
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(_CAB_CSV)
        for r in res:
            w.writerow(_fila_csv(r))
    return ruta


def corr_global(d, ref=None):
    """Correccion informativa del nivel de banda (suma energetica de las 7 octavas) de la posicion respecto de la referencia [dB]."""
    return banda(d["lsweep"]) - banda(d.get("ref", ref))


_CAB_GUI = (_CAB_CSV + [f"Corr_{b}" for b in B] + ["Corr_Global"] + [f"SNR_{b}" for b in B] + ["SNR_Global"]
            + [f"MTI0_{b}" for b in B])   # MTI sin ruido por IR; MTI_ es el de la condicion con ruido


def snr_grupos(pos):
    """Solo visualizacion: una entrada por grupo de mics con el mismo Ln: (mics, SNR[8]) con SNR = Ls promedio del grupo - Ln por banda y global.
    Ruido unico: un solo grupo; independiente: un grupo por mic. El STI usa la SNR de cada mic, sin cambios."""
    g = {}
    for P in sorted(pos, key=lambda P: natural(P[1])):
        g.setdefault(tuple(np.round(pos[P]["ln"], 6)), []).append(P)
    out = []
    for ps in g.values():
        ls = 10 * np.log10(np.mean([10 ** (pos[P]["ls"][:7] / 10) for P in ps], axis=0))
        ln = np.asarray(pos[ps[0]]["ln"])[:7]
        out.append(([P[1] for P in ps], list(ls - ln) + [banda(ls) - banda(ln)]))
    return out


def exportar_sector(res, sector, pos, ref, ruta):
    """Escribe en `ruta` (.xlsx o .csv segun la extension) solo las filas de `sector`, una por IR, con las columnas de _CAB_GUI.
    pos, ref: de la GUI; agregan correccion (por banda y global, informativa), SNR del grupo de ruido y MTI0 de cada mic. Reemplaza el archivo."""
    def corr(r):
        d = (pos or {}).get((r["sector"], r["mic"]))
        if d is None or d["lsweep"] is None:
            return [""] * (len(B) + 1)
        return [round(float(x), 2) for x in d["corr"]] + [round(corr_global(d, ref), 2)]
    def snr(r):
        v = next((x for m, x in gr if r["mic"] in m), None)
        return [round(float(a), 2) for a in v] if v else [""] * (len(B) + 1)
    gr = snr_grupos(pos) if pos and all(d.get("ln") is not None for d in pos.values()) else []
    filas = [[str(x) for x in _fila_csv(r) + corr(r) + snr(r) + [round(r["mti0"][b], 4) for b in B]] for r in res if r["sector"].lower() == sector.lower()]
    if ruta.lower().endswith(".csv"):
        with open(ruta, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(_CAB_GUI)
            w.writerows(filas)
        return ruta
    num = lambda v: float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else (None if v == "" else v)
    wb = Workbook()
    ws = wb.active
    ws.title = "STI"
    ws.append(_CAB_GUI)
    for r in filas:
        ws.append([num(v) for v in r])
    wb.save(ruta)
    return ruta


def escribir_xlsx(equipos, senal, ruido, res, ruta, ls_usado=None, pos=None, ref=None, sectores=None):
    """Hojas Equipment, Signal, Noise (con SNR), STI (por IR), Positions y Sectors (en ingles)."""
    cols = ["125 Hz", "250 Hz", "500 Hz", "1 kHz", "2 kHz", "4 kHz", "8 kHz"]
    wb = Workbook()
    ws = wb.active
    ws.title = "Equipment"
    ws.append(["Name", "Calibration file", "Level [dBFS]", "Ref [dB SPL]", "K [dB]", "Use"])
    for e in equipos:
        if e.K is not None:
            ws.append([e.nombre, os.path.basename(e.tono), round(e.L, 2), e.ref, round(e.K, 2), uso_etiqueta(e.uso)])
    for nombre, g in (("Signal", senal), ("Noise", ruido)) if senal is not None else ():
        ws = wb.create_sheet(nombre)
        ws.append(["File", "Equipment"] + cols + ["LeqA [dB(A)]", "Duration [s]"])
        for n, f, v, d in g["filas"]:
            ws.append([n, f] + [round(float(x), 1) for x in v] + [round(d)])
        ws.append(["Mean (energetic, duration-weighted)", ""] + [round(float(x), 1) for x in g["media"]])
        ws.append(["Std dev", ""] + [round(float(x), 1) for x in g["sd"]])
        if nombre == "Noise":
            ws.append(["SNR = Ls - Ln", ""] + [round(float(x), 1) for x in (senal["media"] - g["media"])])
        elif ls_usado is not None:
            ws.append(["Ls used for STI", ""] + [round(float(x), 1) for x in ls_usado])
    if sectores:  # {sector: (Ls, Ln, equipo)}, un espectro por sector
        ws = wb.create_sheet("Sector levels")
        ws.append(["Sector", "Equipment", "Row"] + cols + ["Band level"])
        for sec, (l_s, l_n, eq) in sectores.items():
            for nom, v in (("Ls", l_s), ("Ln", l_n)):
                ws.append([sec, eq, nom] + [round(float(x), 1) for x in v[:7]] + [round(banda(v), 1)])
    if pos:
        ws = wb.create_sheet("Signal per position")
        ws.append(["Scenario", "Equipment", "N takes", "Row"] + cols)
        for sec, r_ in (ref.items() if isinstance(ref, dict) else [("all positions", ref)]):
            ws.append([f"Reference (mean of reference positions, {sec})", "", "", "Lsweep_ref"] + [round(float(x), 1) for x in r_])
        for (s, m), d in pos.items():
            for nom, k in (("Lsweep(P)", "lsweep"), ("Correction", "corr"), ("Ls(P)", "ls")) + ((("Ln(P)", "ln"),) if "ln" in d else ()):
                ws.append([s, m, d["n"], nom] + [round(float(x), 1) for x in d[k]])
    ws = wb.create_sheet("STI")
    ws.append(["Scenario", "Take", "Equipment", "IR", "STI_male", "STI_female", "STI_N_male", "STI_N_female", "ALcons [%]"] + [f"MTI {c}" for c in cols])
    for r in res:
        ws.append([r["sector"], r["toma"], r["mic"], r["ir"], round(r["sti0"], 3), round(r["sti0_f"], 3),
                   round(r["sti"], 3), round(r["sti_f"], 3), round(r["alcons"], 1)] + [round(r["mti"][b], 3) for b in B])
    ws = wb.create_sheet("Positions")
    ws.append(["Scenario", "Equipment", "N takes", "Mean STI_0", "Mean STI"])
    for s, m, n, a, b in por_posicion(res):
        ws.append([s, m, n, round(a, 3), round(b, 3)])
    ws = wb.create_sheet("Scenarios")
    ws.append(["Scenario", "N", "Mean STI_0", "Std dev STI_0", "Mean STI", "Std dev STI"])
    for s, n, a, sa, b, sb in por_sector(res):
        ws.append([s, n, round(a, 3), round(sa, 3), round(b, 3), round(sb, 3)])
    ws = wb.create_sheet("Results")  # misma estructura que la vista de resultados del wizard (valores numericos)
    ws.append(["Sector", "Position", "Take"] + _COLS_V)
    r2 = lambda v: None if v is None else [round(float(x), 3) for x in v]
    for sec, d in tabla_resultados(res).items():
        for m, tomas, med, sd in d["pos"]:
            for t, v in tomas:
                ws.append([sec, f"{sec}-{m.replace('mic_', 'M')}", t] + r2(v))
            ws.append([sec, f"{sec}-{m.replace('mic_', 'M')}", "Mean"] + r2(med))
            ws.append([sec, f"{sec}-{m.replace('mic_', 'M')}", "Std dev"] + (r2(sd) or ["-"] * len(_COLS_V)))
        ws.append([sec, "Sector mean", ""] + r2(d["media"]))
        ws.append([sec, "Sector std dev", ""] + (r2(d["sd"]) or ["-"] * len(_COLS_V)))
    wb.save(ruta)
    return ruta


def correr(equipos=None, senal_paths=None, fondo_paths=None, ir_dir=DEF_IR, sweeps_dir=DEF_SWEEPS, salida=".",
           truncate=True, masking=True, restar=False, ajustar=True, progreso=print):
    """Flujo completo con rutas por defecto. Sin senal_paths/fondo_paths: Ls y Ln por sector (A, B, C y frontal) con los 8 audios del
    dia 2 y la referencia del recorrido (posiciones_ref). Con ellos: una sola Ls y Ln para todas las IR (flujo anterior).
    Devuelve (res, equipos, senal, ruido, ref, pos); en modo sectores senal = ruido = None y ref = {sector: ref[7]}."""
    equipos = medir_equipos(equipos or equipos_defecto())
    K = k_por_equipo(equipos)
    filas = completas(emparejar(listar_ir(ir_dir), listar_sweeps(sweeps_dir)))
    sec = None
    if senal_paths is None and fondo_paths is None:
        niv = niveles_dia2(K)
        ref, pos, eq = ls_por_sector(filas, K, niv, progreso=lambda m: None)
        sec = {s: (*espectros_sector(niv, s)[:2], eq[s]) for s in ref}
        senal = ruido = ls = None
        res = procesar(filas, pos, None, truncate, masking, progreso)
    else:
        sp, fp = senal_paths or listar(DEF_SENAL), fondo_paths or listar(DEF_FONDO)
        senal = niveles_grupo([(p, None) for p in sp], K)
        ruido = niveles_grupo([(p, None) for p in fp], K)
        ls = restar_fondo(senal["media"], ruido["media"]) if restar else senal["media"]
        ref, pos = ls_por_posicion(filas, K, ls, ajustar, progreso=lambda m: None)
        res = procesar(filas, pos, ruido["media"][:7], truncate, masking, progreso)
    os.makedirs(salida, exist_ok=True)
    escribir_csv(res, os.path.join(salida, "sti_resultados.csv"))
    escribir_xlsx(equipos, senal, ruido, res, os.path.join(salida, "sti_wizard.xlsx"), ls_usado=None if ls is None else ls[:7],
                  pos=pos, ref=ref, sectores=sec)
    return res, equipos, senal, ruido, ref, pos


def _check_ajustes():
    """La media energetica de las correcciones de las posiciones de referencia de cada sector da 0 dB por banda."""
    rng = np.random.default_rng(0)
    for s, n in (("A", 11), ("B", 11), ("C", 5), ("frontal", 11)):
        lsw = {(s, f"mic_{i}"): 60 + 10 * rng.random(7) for i in range(1, n + 1)}
        refs = [P for P in lsw if int(P[1][4:]) <= 4]
        _, corr = ajustes(lsw, refs)
        assert np.allclose(10 * np.log10(np.mean([10 ** (corr[P] / 10) for P in refs], axis=0)), 0, atol=1e-9)
    assert len(posiciones_ref()) > 0


M_PROM, M_DIR = "Promedio + ajuste", "Directa"


def sweep_de_ir(ir):
    """Sweep grabado de una IR (med_sector_A_toma_1_mic_1_IR.wav -> 01_Grabaciones/sector A/med_sector_A_toma_1_mic_1.wav). None si no esta."""
    n = re.sub(r"_IR\w*(\.wav)$", r"\1", os.path.basename(ir), flags=re.I)
    h = glob.glob(os.path.join(G, "**", n), recursive=True)
    return h[0] if h else None


def asignar_por_nombre(rutas, nombres):
    """({nombre: [rutas]}, [sin asignar]). Un archivo va a la fila cuyo nombre aparece en su basename sin extension como token completo
    (sin mayusculas; delimitadores: inicio, fin o cualquier caracter que no sea letra ni digito, el '_' incluido). Si coinciden varios, el mas largo."""
    out, sin = {}, []
    for p in rutas:
        b = os.path.splitext(os.path.basename(p))[0]
        c = [n for n in nombres if n and re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", b, re.I)]
        if c:
            out.setdefault(max(c, key=len), []).append(p)
        else:
            sin.append(p)
    return out, sin


def unicos(listas):
    """Rutas de varias listas sin repetir (un archivo cargado en varias filas cuenta una vez), en orden de aparicion."""
    out = []
    for l in listas:
        out += [p for p in l if p not in out]
    return out


def filas_de_ir(sector, eqs, progreso=print):
    """eqs: [dict(nombre, ir, senal, ruido)]. Una medicion por IR, con su sweep (None y aviso si no se encuentra)."""
    filas = []
    for e in eqs:
        for k, ir in enumerate(e["ir"], 1):
            sw = sweep_de_ir(ir)
            if sw is None:
                progreso(f"AVISO: la IR {os.path.basename(ir)} no tiene sweep en {G}")
            d = parsear_nombre(ir)
            filas.append(dict(escenario=sector, toma=d["toma"] if d else str(k), equipo=e["nombre"], ir=ir, sweep=sw))
    return filas


def media_pond(items):
    """items: [(v[7], duracion)] -> media energetica ponderada por duracion [7]."""
    V, w = np.array([v for v, _ in items]), np.array([d for _, d in items])
    return 10 * np.log10(np.sum(w[:, None] * 10 ** (V / 10), axis=0) / w.sum())


def niveles_audios(rutas, asign, K, cache):
    """{ruta: (v[7] dB SPL, duracion)} con el K del equipo asign[ruta]. cache {ruta: (oct dBFS, dur)} evita releer."""
    out = {}
    for p in rutas:
        e = asign.get(p)
        if e not in K:
            raise KeyError(f"El archivo {os.path.basename(p)} no tiene un equipo calibrado (elegirlo en su combo)")
        if p not in cache:
            o, _, _, dur = niveles_octava(p)
            cache[p] = (np.array(o), dur)
        out[p] = (cache[p][0] + K[e], cache[p][1])
    return out


def _nk(p):
    return os.path.normcase(os.path.abspath(p))


def ls_posiciones(sector, filas, K, eqs, asign, cache, progreso=print):
    """Paso 3. El metodo sale de como se asignaron los audios de senal: los mics (con IR) que comparten el mismo conjunto de archivos
    forman un grupo (medicion promediada en espacio y tiempo): Ls_grupo = media energetica de sus archivos, cada uno una vez, ponderada por duracion;
    Ls(P) = Ls_grupo + [Lsweep(P) - media energetica de Lsweep de los mics del grupo] (un mic sin sweep: aviso y correccion 0).
    Un mic con conjunto propio es una medicion directa: Ls(P) = media de sus audios, sin ajuste.
    Devuelve (n grupos compartidos, {(sector, equipo): dict(lsweep, corr, ls, n, equipo, en_ref, metodo, ref)})."""
    mics = [e for e in eqs if any(f["equipo"] == e["nombre"] for f in filas)]
    for e in mics:
        if not e["senal"]:
            raise ValueError(f"{e['nombre']}: sin audios de señal")
    niv = niveles_audios(unicos(e["senal"] for e in mics), asign, K, cache)
    niv = {_nk(p): v for p, v in niv.items()}
    sw = lambda p: cache[("sw", p)] if ("sw", p) in cache else cache.setdefault(("sw", p), niveles_sweep(p))
    grupos = {}
    for e in mics:
        grupos.setdefault(frozenset(map(_nk, e["senal"])), []).append(e["nombre"])
    pos, ngr = {}, 0
    for clave, nombres in grupos.items():
        ls = media_pond([niv[p] for p in clave])
        nt = lambda n: sum(1 for f in filas if f["equipo"] == n)
        if len(nombres) == 1:
            pos[(sector, nombres[0])] = dict(lsweep=None, corr=np.zeros(7), ls=ls, n=nt(nombres[0]), equipo=nombres[0],
                                             en_ref=False, metodo=M_DIR, ref=None)
            continue
        ngr += 1
        fs = [f for f in filas if f["equipo"] in nombres and f["sweep"]]
        ref, d = ls_sector(fs, K, ls, np.zeros(7), None, progreso, sw) if fs else (None, {})
        for n in nombres:
            if (sector, n) not in d:
                progreso(f"AVISO: {n} no tiene sweep, corrección 0")
                d[(sector, n)] = dict(lsweep=None, corr=np.zeros(7), ls=ls, n=nt(n), equipo=n, en_ref=False)
        for v in d.values():
            v.update(metodo=M_PROM, ref=ref, ls_grupo=ls)
        pos.update(d)
    return ngr, pos


def ln_posiciones(pos, eqs, asign, K, cache):
    """Paso 4. Ln(P) = media energetica de los audios de ruido de la fila, sin ajuste; se guarda en pos[P]['ln']. Devuelve {equipo: Ln[7]}."""
    ln = {}
    for e in eqs:
        if any(P[1] == e["nombre"] for P in pos):
            if not e["ruido"]:
                raise ValueError(f"{e['nombre']}: sin audios de ruido")
            ln[e["nombre"]] = media_pond(list(niveles_audios(e["ruido"], asign, K, cache).values()))
    for P, d in pos.items():
        d["ln"] = ln[P[1]]
    return ln


def procesar_gui(sector, eqs, K, asign, masking=True, progreso=print):
    """Pasos 3 a 5 de la GUI en un solo llamado. asign: {ruta: equipo} de los audios de señal y ruido. Devuelve (n grupos, pos, res)."""
    cache = {}
    filas = filas_de_ir(sector, eqs, progreso)
    ngr, pos = ls_posiciones(sector, filas, K, eqs, asign, cache, progreso)
    ln_posiciones(pos, eqs, asign, K, cache)
    return ngr, pos, procesar([f for f in filas if (f["escenario"], f["equipo"]) in pos], pos, None, True, masking, progreso)


def verificar_gui(tol=0.002):
    """Reproduce el sector A (SVAN) y el frontal (SVAN y ECM8000) como la GUI (mic i con sus IR, senal y ruido asignados a todos
    los equipos) y compara el STI+N por IR con resultados/sti/sti_resultados_v2.csv. Lento (procesa 77 IR)."""
    K = k_por_equipo(medir_equipos(equipos_defecto()))
    assert round(K[SVAN], 2) == 109.00 and round(K[ECM], 2) == 108.68, K
    with open(os.path.join(RES, "sti", "sti_resultados_v2.csv"), newline="", encoding="utf-8") as fh:
        v2 = {(r["scenario"].lower(), r["take"], r["mic"].replace("Mic ", "mic_")): float(r["STI_N_male"]) for r in csv.DictReader(fh)}
    for sector, aud in (("A", [("svan", SVAN)]), ("frontal", [("svan", SVAN), ("ecm8000", ECM)])):
        ps = {t: [os.path.join(DEF_DIA2, f"{t}_sector_{sector}_{suf}.wav") for suf, _ in aud] for t in ("señal", "ruido")}
        asign = {p: eq for t in ps for p, (_, eq) in zip(ps[t], aud)}
        irs = listar_ir(os.path.join(DEF_IR, f"sector {sector}"))
        mic = lambda n: [p for p in irs if parsear_nombre(p)["equipo"] == f"mic_{n}"]
        eqs = [dict(nombre=f"mic_{n}", ir=mic(n), senal=ps["señal"], ruido=ps["ruido"]) for n in range(1, 12)]
        eqs += [dict(nombre=q, ir=[], senal=ps["señal"], ruido=ps["ruido"]) for _, q in aud]  # sin IR: no entran al calculo
        avisos = []
        ngr, pos, res = procesar_gui(sector, eqs, K, asign, progreso=lambda m: avisos.append(m) if m.startswith("AVISO") else None)
        assert not avisos and ngr == 1 and all(d['metodo'] == M_PROM for d in pos.values()), (avisos, ngr)
        c = np.array([d["corr"] for d in pos.values()])
        assert np.allclose(10 * np.log10(np.mean(10 ** (c / 10), axis=0)), 0, atol=1e-9)  # media de correcciones = 0
        m = 10 * np.log10(np.mean([10 ** (d["ls"] / 10) for d in pos.values()], axis=0))
        assert np.abs(m - next(iter(pos.values()))["ls_grupo"]).max() <= 0.01   # media energetica de Ls(P) = Ls del audio del grupo
        assert len(res) == sum(1 for k in v2 if k[0] == sector.lower())
        dif = max(abs(r["sti"] - v2[(r["sector"].lower(), r["toma"], r["mic"])]) for r in res)
        assert dif <= tol, (sector, dif)
        print(f"sector {sector}: {len(eqs)} equipos, {len(res)} IR, {len(pos)} posiciones, max |STI+N - v2| = {dif:.5f}")


def _check_grupos():
    """El metodo sale de los audios de senal compartidos: mismo audio -> Promedio + ajuste (media de correcciones 0); distintos -> Directa."""
    nom = ["m1", "m2", "m3"]
    K = {n: 0.0 for n in nom}
    asign = {"a": "m1", "b": "m2", "c": "m3"}
    cache = {("sw", "s" + n): [60 + 5 * i] * 7 for i, n in enumerate(nom)}  # niveles de sweep distintos
    cache.update({p: (np.full(7, 50.0 + 3 * i), 10.0) for i, p in enumerate("abc")})
    filas = [dict(escenario="X", toma="1", equipo=n, ir="ir" + n, sweep="s" + n) for n in nom]
    def corre(senal):
        eqs = [dict(nombre=n, ir=["ir" + n], senal=senal[i], ruido=[]) for i, n in enumerate(nom)]
        ngr, pos = ls_posiciones("X", filas, K, eqs, asign, cache, progreso=lambda m: None)
        return ngr, {P[1]: d for P, d in pos.items()}
    media0 = lambda ds: np.allclose(10 * np.log10(np.mean([10 ** (d["corr"] / 10) for d in ds], axis=0)), 0, atol=1e-9)
    ngr, p = corre([["a"]] * 3)
    assert ngr == 1 and all(d["metodo"] == M_PROM for d in p.values()) and media0(p.values())
    assert abs(p["m1"]["corr"][0]) > 1 and np.allclose(p["m1"]["ls"] - p["m1"]["corr"], 50.0)  # Ls = Ls_grupo + correccion
    ngr, p = corre([["a"], ["b"], ["c"]])
    assert ngr == 0 and all(d["metodo"] == M_DIR and not d["corr"].any() for d in p.values())
    assert np.allclose(p["m2"]["ls"], 53.0)
    ngr, p = corre([["a"], ["a"], ["c"]])
    assert ngr == 1 and p["m3"]["metodo"] == M_DIR and p["m1"]["metodo"] == M_PROM and media0([p["m1"], p["m2"]])


def _check():
    _check_ajustes()
    _check_grupos()
    d = parsear_nombre(r"C:\x\sector A\med_sector_A_toma_2_mic_10_IR.wav")
    assert d == dict(escenario="A", toma="2", equipo="mic_10", es_ir=True), d
    assert parsear_nombre("med_sector_Frontal_toma_1_mic_3.wav")["es_ir"] is False
    assert parsear_nombre("med_sector_A_toma_1_mic_1_35s.wav") is None and parsear_nombre("otro.wav") is None
    g = []
    agregar_archivos(g, ["a/med_sector_A_toma_1_mic_1.wav", "a/med_sector_A_toma_1_mic_1_IR.wav", "x/raro.wav"], "L")
    assert len(g) == 2 and g[0]["ir"] and g[0]["sweep"] and set(lotes(g)) == {"L"}
    f = emparejar(["a/med_sector_A_toma_1_mic_1_IR.wav", "b/raro_IR.wav"], ["z/med_sector_A_toma_1_mic_1.wav"])
    assert len(f) == 2 and f[1]["ir"] and f[1]["sweep"] and not f[0]["escenario"], f
    mk = lambda mic, toma, x: dict(sector="A", mic=mic, toma=toma, mti={b: x for b in B}, sti0=x, sti0_f=x, sti=x, sti_f=x, alcons=x)
    t = tabla_resultados([mk("mic_1", "1", .2), mk("mic_1", "2", .4), mk("mic_2", "1", .6)])["A"]
    assert abs(t["pos"][0][2][9] - .3) < 1e-9 and t["pos"][1][3] is None and abs(t["media"][9] - .45) < 1e-9
    ra = [mk("mic_1", "1", .2), mk("mic_1", "2", .4), mk("mic_2", "1", .6)]
    for r in ra:
        r["mti0"] = {b: r["sti"] + .1 for b in B}
    j = jerarquia(ra)["A"]
    assert abs(j["v"][0] - .45) < 1e-9 and np.allclose(j["sd"][0], np.std([.3, .6], ddof=1)) and j["pos"][1][2] is None
    assert np.allclose(j["pos"][0][2][0], np.std([.2, .4], ddof=1)) and j["pos"][0][3][1][0] == "Toma 2" and abs(jerarquia(ra, "sti0", "mti0")["A"]["v"][3] - .55) < 1e-9
    assert abs(j["pos"][0][3][0][1][2] - alcons(.2)) < 1e-9 and abs(j["v"][1] - .45) < 1e-9   # ALcons por toma; female (mk: igual al male)
    assert fmt(.4567) == "0,457" and fmt(None) == "—"
    assert equipo_de("calibracion_mic_3.wav") == "mic_3" and equipo_de("SVAN0004_1_señal.WAV") == "svan"
    assert equipo_de("ruido_de_fondo_post_carrera.wav") == "ecm8000"
    f = ["med_sector_A_toma_1_mic_1_IR.wav", "med_sector_A_toma_2_mic_1_IR.wav", "med_sector_A_toma_1_mic_10_IR.wav", "otro.wav",
         "calibracion_mic_1.wav", "svan_tono_calibracion.WAV"]
    a, sin = asignar_por_nombre(f, ["mic_1", "mic_10", "svan"])
    assert a == {"mic_1": [f[0], f[1], f[4]], "mic_10": [f[2]], "svan": [f[5]]} and sin == ["otro.wav"], (a, sin)


if __name__ == "__main__":
    _check()
    if sys.argv[1:] == ["--verificar-gui"]:
        verificar_gui()
        sys.exit()
    t0 = time.time()
    res, equipos, senal, ruido, ref, pos = correr(salida=sys.argv[1] if len(sys.argv) > 1 else "sti_salida", progreso=lambda m: None)
    f = lambda v: " ".join(f"{x:5.1f}" for x in v)
    print("K:", {e.nombre: round(e.K, 2) for e in equipos if e.nombre in (SVAN, ECM, "mic_1")})
    if senal is None:
        print("Lsweep_ref por sector (125..8k):", {k: f(v) for k, v in ref.items()})
        print("posiciones de referencia:", {s: sum(d["en_ref"] for P, d in pos.items() if P[0].lower() == s.lower()) for s in SECTORES})
    else:
        print("Ls (125..8k | LeqA):", f(senal["media"][:7]), "|", f(senal["media"][7:]))
        print("Ln (125..8k | LeqA):", f(ruido["media"][:7]), "|", f(ruido["media"][7:]))
        print("Lsweep_ref todas las posiciones (125..8k):", f(ref))
    print(f"{len(res)} IR en {time.time() - t0:.0f} s")
    for s, n, a, sa, b, sb in por_sector(res):
        print(f"sector {s:8s} n={n:3d}  STI_0 {a:.3f} ± {sa:.3f}   STI {b:.3f} ± {sb:.3f}")
    for s, d in tabla_resultados(res).items():
        print(f"sector {s:8s} " + "  ".join(f"{n} {d['media'][i]:.3f} ± {d['sd'][i]:.3f}" for n, i in
                                                          (("STI_male", 7), ("STI_female", 8), ("STI_N_male", 9), ("STI_N_female", 10)))
              + "  (entre posiciones)")
