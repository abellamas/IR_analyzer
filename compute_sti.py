"""
Calcula el Speech Transmission Index (STI) a partir de una respuesta al
impulso (IR) real medida por deconvolucion de Farina (ver compute_ir.py),
mas una grabacion de la senal de prueba y una grabacion del piso de ruido,
ambas en el punto receptor.

Metodo: indirecto (el que usa Aurora), IEC 60268-16. Para cada banda de
octava se filtra la IR, se calcula la MTF(F) directamente desde la
envolvente de energia h^2(t) (resultado de Schroeder) para las 14
frecuencias de modulacion, se corrige por el SNR medido (grabacion vs.
piso de ruido, en esa banda), se normaliza cada (banda, F) a un indice de
transmision TI en [0, 1] y se promedia dentro de cada banda -> MTI_k (el
"Band STI" que muestra Aurora). El STI final combina las 7 bandas con los
pesos alpha de IEC 60268-16 (voz masculina, ed. 4/5) menos un termino beta
que resta la redundancia entre bandas adyacentes.

Opcional (masking=True, exige niveles en dB SPL): enmascaramiento auditivo y umbral de
recepcion de la IEC 60268-16 ed. 3. m'' = m' * I_k / (I_k + I_am,k + I_rs,k), con I_am,k = I_(k-1) * amf
(amf por escalones segun el nivel de la banda k-1) e I_rs,k el umbral absoluto de la banda.

Bandas: FilterBank (filterbank.py, IEC 61260-1, octavas 125-8000 Hz), IR filtrada
con una sola pasada causal. Cada banda se recorta en el cruce de Lundeby
(_lundeby de compute_tr.py) antes de calcular la MTF (truncate=True).
Calibracion opcional: tono de 94 dB SPL a 1 kHz -> niveles en dB SPL.

Uso:
    python compute_sti.py IR.wav GRABACION.wav RUIDO.wav [--cal CAL.wav] [--no-truncate]

ir: salida de compute_ir.py (o cualquier IR ya deconvolucionada).
rec: grabacion IN SITU del sweep (la misma que usaste como entrada de
     compute_ir.py) en el punto receptor -- contiene senal+ruido mezclados,
     no el sweep seco. Misma sesion/microfono/ganancia que el archivo de
     ruido, para que los niveles relativos en dBFS sean comparables.
noise: grabacion del piso de ruido (silencio) en el mismo punto receptor.
"""
import argparse
import functools

import numpy as np
import soundfile as sf
from scipy.signal import hilbert

from compute_tr import _lundeby
from filterbank import FilterBank

BANDAS_OCTAVA = [125, 250, 500, 1000, 2000, 4000, 8000]
FRECUENCIAS_MODULACION = [0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0, 6.25, 8.0, 10.0, 12.5]

# IEC 60268-16 tabla A.1, voz masculina (ed. 4/5). alpha: peso por banda.
# beta: resta de redundancia con la banda siguiente (no hay beta despues de 8000 Hz).
ALPHA = {125: 0.085, 250: 0.127, 500: 0.230, 1000: 0.233, 2000: 0.309, 4000: 0.224, 8000: 0.173}
BETA = {125: 0.085, 250: 0.078, 500: 0.065, 1000: 0.011, 2000: 0.047, 4000: 0.095}

# IEC 60268-16, voz femenina: sin banda de 125 Hz. alpha 250 Hz - 8 kHz; beta 250 Hz - 4 kHz (resta con la banda siguiente).
ALPHA_F = {250: 0.117, 500: 0.223, 1000: 0.216, 2000: 0.328, 4000: 0.250, 8000: 0.194}
BETA_F = {250: 0.099, 500: 0.066, 1000: 0.062, 2000: 0.025, 4000: 0.076}

# IEC 60268-16 ed. 3: umbral de recepcion absoluto L_rs por octava (dB SPL) y factor de enmascaramiento amf
L_RS = {125: 46.0, 250: 27.0, 500: 12.0, 1000: 6.5, 2000: 7.5, 4000: 8.0, 8000: 12.0}
AMF_ESCALONES = [(46, 0.0), (56, 1e-4), (66, 3.16e-4), (76, 3.162e-3), (86, 0.01), (96, 0.0316)]  # (limite superior excl., amf)

CAL_SPL = 94.0  # nivel del tono de calibracion (dB SPL, 1 kHz)
P_REF_SPL = 20e-6


def to_mono(x):
    return x if x.ndim == 1 else x.mean(axis=1)


@functools.lru_cache(maxsize=None)
def _banco(sr):
    return FilterBank(sr, bands="1/1", fmin=125, fmax=8000)


def niveles_dbfs(x, sr):
    """Nivel RMS por banda de octava en dBFS (p_ref=1): {fc: dB}."""
    freqs, lv = _banco(sr).leq(x, p_ref=1.0)
    return {int(f): float(l) for f, l in zip(freqs, lv)}


def offset_calibracion(cal, sr):
    """dB a sumar a dBFS para obtener dB SPL: 94 - nivel de la banda de 1 kHz del tono."""
    return CAL_SPL - niveles_dbfs(cal, sr)[1000]


def alcons(sti):
    """%ALcons (Peutz) a partir del STI."""
    return 170.5405 * np.exp(-5.419 * sti)


def mtf_from_ir(ir_band, sr):
    """MTF(F) (14 frecuencias de modulacion) desde la envolvente h^2(t) de una IR ya filtrada en una banda."""
    h2 = ir_band.astype(np.float64) ** 2
    t = np.arange(len(h2)) / sr
    denom = np.trapezoid(h2, t)
    if denom <= 0:
        return {F: 0.0 for F in FRECUENCIAS_MODULACION}
    return {
        F: float(np.abs(np.trapezoid(h2 * np.exp(-2j * np.pi * F * t), t)) / denom)
        for F in FRECUENCIAS_MODULACION
    }


def amf(nivel_db):
    """Factor de enmascaramiento segun el nivel total (dB SPL, redondeado al entero) de la banda inferior."""
    n = round(nivel_db)
    for lim, a in AMF_ESCALONES:
        if n < lim:
            return a
    return 0.1


def factores_masking(i_tot):
    """{fc: I_k / (I_k + I_am,k + I_rs,k)}. i_tot: {fc: intensidad total de la banda, 10^(dB SPL/10)}."""
    f = {}
    for k, fc in enumerate(BANDAS_OCTAVA):
        i_am = i_tot[BANDAS_OCTAVA[k - 1]] * amf(10 * np.log10(i_tot[BANDAS_OCTAVA[k - 1]])) if k else 0.0
        f[fc] = i_tot[fc] / (i_tot[fc] + i_am + 10 ** (L_RS[fc] / 10))
    return f


def snr_ap_de_m(m_total):
    if m_total >= 1:
        return 15.0
    if m_total <= 0:
        return -15.0
    return float(np.clip(10 * np.log10(m_total / (1 - m_total)), -15, 15))


def sti_desde_mtf(mtf, snr, mask=None):
    """TI -> MTI por banda -> STI (alpha/beta). mtf y snr: {fc: ...}. mask: {fc: factor} de factores_masking (opcional).
    Devuelve (sti, mti_banda)."""
    mti = {}
    for fc in BANDAS_OCTAVA:
        g = mask[fc] if mask else 1.0
        ti = [(snr_ap_de_m(mtf[fc][F] / (1 + 10 ** (-snr[fc] / 10)) * g) + 15) / 30
              for F in FRECUENCIAS_MODULACION]
        mti[fc] = float(np.mean(ti))  # "Band STI" (0-1), como en Aurora
    suma_alpha = sum(ALPHA[fc] * mti[fc] for fc in BANDAS_OCTAVA)
    suma_beta = sum(BETA[lo] * np.sqrt(mti[lo] * mti[hi])
                    for lo, hi in zip(BANDAS_OCTAVA[:-1], BANDAS_OCTAVA[1:]))
    return float(np.clip(suma_alpha - suma_beta, 0, 1)), mti


def sti_female(mti):
    """STI con el espectro de voz femenino a partir de los MTI por banda {fc: MTI}.
    Supuesto: se usan los mismos m'' (MTI) del escenario con ruido, porque la senal Ls medida es la misma;
    solo cambian los pesos alpha/beta y se descarta la banda de 125 Hz."""
    bandas = BANDAS_OCTAVA[1:]
    suma_alpha = sum(ALPHA_F[fc] * mti[fc] for fc in bandas)
    suma_beta = sum(BETA_F[lo] * np.sqrt(mti[lo] * mti[hi]) for lo, hi in zip(bandas[:-1], bandas[1:]))
    return float(np.clip(suma_alpha - suma_beta, 0, 1))


def calcular_STI_desde_ir(ir, sr_ir, rec, sr_rec, noise, sr_noise, truncate=True,
                          cal=None, cal_sr=None, snr_override=None, k_db=None, ln_spl=None, masking=False, ls_spl=None):
    """STI desde IR + grabacion de senal + piso de ruido (+ tono de calibracion opcional).

    truncate: recorta cada banda en el cruce de Lundeby antes de la MTF. Si Lundeby falla
      en una banda se usa la IR completa y detalle[fc]["lundeby"] es False (t_trunc = duracion).
    cal: tono de 94 dB SPL a 1 kHz -> Ls y Ln en dB SPL (sin cal, dBFS). No afecta al SNR.
    snr_override: {fc: dB} fuerza el SNR por banda (solo para comparar contra otros programas).
    k_db: factor de calibracion K (dB, SPL = dBFS + K), alternativa a cal. Los niveles salen en dB SPL.
    ln_spl: ruido por octava en dB SPL (7 valores, 125 Hz - 8 kHz) que reemplaza al calculado desde noise; SNR = Ls - Ln.
      Con ln_spl, noise puede ser None (Ls sin restar ruido) o el ruido del dia 1 a restar en energia de la grabacion.
    ls_spl: senal por octava en dB SPL (7 valores, como Aurora: un unico espectro para todas las IR); exige ln_spl y
      reemplaza a la grabacion (rec puede ser None, y noise tambien).
    masking: aplica enmascaramiento y umbral (IEC 60268-16 ed. 3); exige k_db o cal.
    Devuelve (sti, mti_banda, detalle); detalle[fc] = mtf, snr_medido, Ls, Ln, t_trunc, lundeby.
    """
    if (rec is not None and sr_ir != sr_rec) or (noise is not None and sr_ir != sr_noise) or (cal is not None and cal_sr != sr_ir):
        raise ValueError(f"Sample rates distintos: ir={sr_ir}, rec={sr_rec}, noise={sr_noise}, cal={cal_sr}")
    if noise is None and ln_spl is None:
        raise ValueError("Falta el ruido: pasar noise o ln_spl")
    if rec is None and ls_spl is None:
        raise ValueError("Falta la senal: pasar rec o ls_spl")
    if ls_spl is not None and (ln_spl is None or len(ls_spl) != len(BANDAS_OCTAVA)):
        raise ValueError("ls_spl: se esperan 7 valores y ln_spl")
    if k_db is not None and cal is not None:
        raise ValueError("Pasar k_db o cal, no ambos")
    sr = sr_ir
    offset = k_db if k_db is not None else offset_calibracion(cal, sr) if cal is not None else 0.0
    absoluto = k_db is not None or cal is not None or ls_spl is not None
    if (masking or ln_spl is not None) and not absoluto:
        raise ValueError("masking y ln_spl exigen niveles absolutos: pasar k_db o cal")
    if ln_spl is not None and len(ln_spl) != len(BANDAS_OCTAVA):
        raise ValueError("ln_spl: se esperan 7 valores (125 Hz - 8 kHz)")

    ir_bandas = _banco(sr).filter_bands(ir, zero_phase=False)
    l_sn = niveles_dbfs(rec, sr) if ls_spl is None else None
    l_n = niveles_dbfs(noise, sr) if noise is not None else None

    detalle = {}
    snr = {}
    for fc in BANDAS_OCTAVA:
        h, sr_w = ir_bandas[fc]
        t_trunc, lundeby = len(h) / sr_w, False
        if truncate:
            _, n_cross = _lundeby(np.abs(hilbert(h)) ** 2, sr_w)
            if n_cross is not None:
                h, t_trunc, lundeby = h[:n_cross], n_cross / sr_w, True
        mtf = mtf_from_ir(h, sr_w)

        # grabacion = senal + ruido no correlacionado: Sig = (Sig+N) - N (IEC 60268-16)
        if ls_spl is not None:
            e_sig, ls = 1.0, float(ls_spl[BANDAS_OCTAVA.index(fc)])
        else:
            e_sig = 10 ** (l_sn[fc] / 10) - (10 ** (l_n[fc] / 10) if l_n is not None else 0.0)
            ls = 10 * np.log10(e_sig) + offset if e_sig > 0 else float("nan")
        ln = ln_spl[BANDAS_OCTAVA.index(fc)] if ln_spl is not None else l_n[fc] + offset
        sn = (ls - offset - l_n[fc]) if ln_spl is None else (ls - ln)  # con ls_spl/ln_spl: Ls - Ln
        snr[fc] = sn if e_sig > 0 else -15.0  # ruido >= grabacion: SNR minimo util
        if snr_override:
            snr[fc] = snr_override[fc]
        detalle[fc] = {"mtf": mtf, "snr_medido": snr[fc], "Ls": ls, "Ln": ln,
                       "t_trunc": t_trunc, "lundeby": lundeby}

    mask = None
    if masking:  # intensidad total de la banda = senal + ruido (dB SPL)
        es = {fc: 10 ** (detalle[fc]["Ls"] / 10) if np.isfinite(detalle[fc]["Ls"]) else 0.0 for fc in BANDAS_OCTAVA}
        i_tot = {fc: es[fc] + 10 ** (detalle[fc]["Ln"] / 10) for fc in BANDAS_OCTAVA}
        mask = factores_masking(i_tot)
        for fc in BANDAS_OCTAVA:
            detalle[fc]["masking"] = mask[fc]
    sti, mti = sti_desde_mtf({fc: detalle[fc]["mtf"] for fc in BANDAS_OCTAVA}, snr, mask)
    return sti, mti, detalle


def interpretar(sti):
    if sti < 0.30:
        return "Mala"
    if sti < 0.45:
        return "Pobre"
    if sti < 0.60:
        return "Aceptable"
    if sti < 0.75:
        return "Buena"
    return "Excelente"


def main():
    ap = argparse.ArgumentParser(description="STI desde IR real (Farina) + grabacion de senal + piso de ruido")
    ap.add_argument("ir", help="WAV de la IR (salida de compute_ir.py)")
    ap.add_argument("rec", help="WAV de la grabacion de la senal de prueba en el punto receptor")
    ap.add_argument("noise", help="WAV del piso de ruido en el punto receptor")
    ap.add_argument("--cal", help="WAV del tono de calibracion (94 dB SPL, 1 kHz): niveles en dB SPL")
    ap.add_argument("--no-truncate", action="store_true", help="no recortar la IR en el cruce de Lundeby")
    args = ap.parse_args()

    ir, sr_ir = sf.read(args.ir, always_2d=False)
    rec, sr_rec = sf.read(args.rec, always_2d=False)
    noise, sr_noise = sf.read(args.noise, always_2d=False)
    cal = sr_cal = None
    if args.cal:
        cal, sr_cal = sf.read(args.cal, always_2d=False)
        cal = to_mono(cal)

    sti, mti_banda, detalle = calcular_STI_desde_ir(
        to_mono(ir), sr_ir, to_mono(rec), sr_rec, to_mono(noise), sr_noise,
        truncate=not args.no_truncate, cal=cal, cal_sr=sr_cal)

    u = "dB SPL" if cal is not None else "dBFS"
    print(f"STI = {sti:.3f}  ({interpretar(sti)})   ALcons = {alcons(sti):.1f} %")
    print()
    print(f"{'Banda':>6} {'SNR [dB]':>9} {'MTI':>6} {'Ls [' + u + ']':>14} {'Ln [' + u + ']':>14} {'t_trunc [s]':>12}")
    for fc in BANDAS_OCTAVA:
        d = detalle[fc]
        print(f"{fc:>6} {d['snr_medido']:>9.1f} {mti_banda[fc]:>6.3f} {d['Ls']:>14.1f} {d['Ln']:>14.1f} "
              f"{d['t_trunc']:>12.3f}" + ("" if d["lundeby"] or args.no_truncate else "  (Lundeby fallo: IR completa)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
