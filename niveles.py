"""Niveles de audios de calibracion y ruido de fondo (compartido por la GUI y los scripts de codigo_abel).

medir_tono: nivel del tono del calibrador en el tercio de octava de 1 kHz (tramo estable) -> K = 94 - L_dBFS.
niveles_octava: Leq por octava 125 Hz - 8 kHz, LeqA y LeqZ (dBFS).
niveles_sweep: Leq por octava (dBFS) del tramo donde suena el sweep (ventanas de 1 s a menos de 10 dB del maximo).
lf95: LF95 por octava (ponderacion temporal F, percentil 5, sin el primer segundo).
"""
import os

import numpy as np
import soundfile as sf
from scipy.signal import bilinear_zpk, butter, lfilter, oaconvolve, resample_poly, sosfilt, sosfreqz, zpk2sos

from filterbank import FilterBank

BANDAS = [125, 250, 500, 1000, 2000, 4000, 8000]
TAU_F, DESCARTE_S, N_PCT = 0.125, 1.0, 95


def medir_tono(p):
    """Tono del calibrador: ventanas de 1 s, se descartan la primera, la ultima y las que se apartan > 0,5 dB de la mediana.
    Devuelve dict(L [dBFS], sd, dur, sr, f, clip)."""
    x, sr = sf.read(p, always_2d=True)
    x = x[:, 0]
    fb = FilterBank(sr=sr, bands='1/3', fmin=1000, fmax=1000)
    lev = lambda s: fb.leq(s, p_ref=1.0)[1][0]
    nw = len(x) // sr
    lw = np.array([lev(x[i*sr:(i+1)*sr]) for i in range(nw)])
    ok = np.zeros(nw, bool); ok[1:-1] = True
    ok &= np.abs(lw - np.median(lw[ok])) <= 0.5
    seg = np.concatenate([x[i*sr:(i+1)*sr] for i in np.where(ok)[0]])
    return dict(L=float(lev(seg)), sd=float(lw[ok].std()), dur=int(ok.sum()), sr=sr, f=os.path.basename(p),
                clip=bool(np.abs(x).max() >= 0.999))


def tramo_sweep(x, sr):
    """Solo las ventanas de 1 s cuyo nivel esta a menos de 10 dB del maximo de la grabacion."""
    lw = np.array([10*np.log10(np.mean(x[i*sr:(i+1)*sr]**2) + 1e-30) for i in range(len(x)//sr)])
    return np.concatenate([x[i*sr:(i+1)*sr] for i in np.where(lw > lw.max() - 10)[0]])


def niveles_sweep(p):
    """Leq por octava 125 Hz - 8 kHz (dBFS, lista de 7) del tramo con sweep de la grabacion p."""
    x, sr = sf.read(p, always_2d=True)
    x = x[:, 0] - x[:, 0].mean()
    return list(FilterBank(sr=sr, bands='1/1', fmin=125, fmax=8000).leq(tramo_sweep(x, sr), p_ref=1.0)[1])


def a_weighting_sos(sr):
    # bilineal: a 48 kHz se desvia arriba de 10 kHz (-13 dB en 16 kHz), por eso se usa con la senal sobremuestreada x4
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    p = -2*np.pi*np.array([f1, f1, f2, f3, f4, f4])
    z, pz, k = bilinear_zpk([0, 0, 0, 0], p, 1.0, sr)
    sos = zpk2sos(z, pz, k)
    _, h = sosfreqz(sos, worN=[1000], fs=sr)
    sos[0, :3] /= abs(h[0])                      # 0 dB a 1 kHz
    return sos


def niveles_octava(p, filtro=None):
    """(Leq por octava [dBFS], LeqA, LeqZ, duracion [s]). LeqZ limitado a 10 Hz - 20 kHz (pasaaltos Butterworth 4 a 10 Hz).
    filtro: funcion sr -> FIR, p. ej. fir_inversa_a de svan_sin_A.py para deshacer una grabacion con ponderacion A."""
    x, sr = sf.read(p, always_2d=True)
    x = x[:, 0] - x[:, 0].mean()
    if filtro is not None:
        x = oaconvolve(x, filtro(sr), mode="same")
    fb = FilterBank(sr=sr, bands='1/1', fmin=125, fmax=8000)
    _, oct_ = fb.leq(x, p_ref=1.0)
    la = 10*np.log10(np.mean(sosfilt(a_weighting_sos(4*sr), resample_poly(x, 4, 1))**2))
    lz = 10*np.log10(np.mean(sosfilt(butter(4, 10, 'highpass', fs=sr, output='sos'), x)**2))
    return list(oct_), la, lz, round(len(x)/sr, 1)


def lf_percentil(y, sr):
    """Nivel con ponderacion temporal F (exponencial) y su percentil superado el N_PCT % del tiempo."""
    a = 1 - np.exp(-1 / (TAU_F * sr))
    env = lfilter([a], [1, a - 1], y**2)[int(DESCARTE_S * sr):]
    return float(10*np.log10(np.percentile(env, 100 - N_PCT) + 1e-30))   # percentil sobre energia = sobre dB


def lf95(p):
    """([LF95 por octava, dBFS], duracion [s])."""
    x, sr = sf.read(p, always_2d=True)
    x = x[:, 0] - x[:, 0].mean()
    bandas = FilterBank(sr=sr, bands='1/1', fmin=125, fmax=8000).filter_bands(x)
    return [lf_percentil(*bandas[f]) for f in BANDAS], round(len(x)/sr, 1)
