"""
Fractional octave filter bank with IEC 61260-1 compliance.

Supports 1/1, 1/3, 1/6, 1/12 and 1/24 octave band analysis.
Uses staged decimation for numerical stability across 20 Hz – 20 kHz.
"""

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, decimate as _scipy_decimate

# ── IEC 61260-1 nominal center frequencies ────────────────────────────────────

_NOMINAL_OCTAVE = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]

_NOMINAL_THIRD = [
    20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160,
    200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600,
    2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000,
]

# All known IEC nominals used for matching in sub-1/3 octave bands
_ALL_IEC_NOMINALS = set(_NOMINAL_OCTAVE + _NOMINAL_THIRD)

# ── Default filter order per band resolution N ────────────────────────────────
# Narrower bands require higher order to maintain adequate selectivity.

# butter(N, bandpass) en scipy da 2N polos: N=12 -> 24 polos (1/1), N=4 -> 8 polos (1/3).
# Octava: orden 12 (24 polos). Con orden 3 la octava IIR leia hasta 5 dB mas que la FFT (faldas suaves dejan pasar
# bandas vecinas mas fuertes, aun dentro de la mascara clase 1); con 12 queda a ~0.3 dB (diag_filtros_octava.py).
_DEFAULT_ORDER = {1: 12, 3: 4, 6: 8, 12: 12, 24: 16}

# IEC 61260-1 §5.4: base 10, G = 10^(3/10)
_G = 10 ** (3 / 10)

# ── Decimation groups ─────────────────────────────────────────────────────────
# (max_nominal_fc, [staged decimation factors])
# Group A: sr → ÷5 → ÷10  (~882 Hz,  Nyquist ~441 Hz) → covers 20–250 Hz
# Group B: sr → ÷5         (~8820 Hz, Nyquist ~4410 Hz) → covers ~280–2500 Hz
# Group C: no decimation   (sr)                          → covers ~2800–20000 Hz
# Valid for sr = 44100 Hz and 48000 Hz.

_GROUPS = [
    (250,   [5, 10]),
    (2500,  [5]),
    (20000, []),
]

# Octavas: la mascara IEC 61260-1 clase 1 exige fc <= ~sr_work/40 por el alabeo de la
# transformacion bilineal (250 Hz a 960 Hz y 2000 Hz a 9600 Hz la violaban).
_GROUPS_OCTAVE = [
    (125,   [5, 10]),
    (1000,  [5]),
    (20000, []),
]

# Mascara clase 1 de la IEC 61260-1 (octava): (exponente de G, atenuacion min dB, max dB), mismos puntos que check_iec61260.py
MASCARA_C1 = [(0, -.4, .4), (1/8, -.4, .5), (1/4, -.4, .7), (3/8, -.4, 1.4), (.5 - 1e-6, -.4, 5.3),
              (.5 + 1e-6, 1.2, np.inf), (1, 16.6, np.inf), (2, 40.5, np.inf), (3, 60, np.inf), (4, 70, np.inf)]

# ── Helpers ───────────────────────────────────────────────────────────────────

_VALID_BANDS = ('octave', '1/1', '1/3', '1/6', '1/12', '1/24')


def _parse_N(bands):
    if bands in ('octave', '1/1'):
        return 1
    try:
        return int(bands.split('/')[1])
    except (IndexError, ValueError):
        raise ValueError(f"bands must be one of {_VALID_BANDS}")


def _round_sig(x, sig=3):
    if x == 0:
        return 0.0
    mag = 10 ** (int(np.floor(np.log10(abs(x)))) - (sig - 1))
    return round(x / mag) * mag


def _to_nominal(f_exact, tol=0.02):
    """Returns nearest IEC 61260 nominal if within tol, else rounds to 3 sig figs."""
    for f_nom in _ALL_IEC_NOMINALS:
        if abs(f_exact - f_nom) / f_nom <= tol:
            return f_nom
    return _round_sig(f_exact, 3)


# ── FilterBank ────────────────────────────────────────────────────────────────

class FilterBank:
    """
    Fractional octave filter bank with IEC 61260-1 compliance.

    - 1/1 and 1/3 octave: IEC 61260-1 nominal frequencies + base-10 exact values
    - 1/6, 1/12, 1/24:    generated via base-10 formula (IEC 61260-1 §5.4); IEC nominals reused where
                          they match within 2%, otherwise rounded to 3 sig figs

    Uses staged decimation for low-frequency numerical stability.

    Parameters
    ----------
    sr    : int     sample rate in Hz (default: 44100)
    bands : str     '1/1'/'octave', '1/3', '1/6', '1/12', '1/24' (default: '1/3')
    fmin  : float   lowest center frequency in Hz (default: 20)
    fmax  : float   highest center frequency in Hz (default: 20000)
    order : int     Butterworth filter order. None → auto based on band resolution.

    Examples
    --------
    fb = FilterBank(sr=44100, bands='1/3')
    freqs, levels = fb.leq(signal, method='iir')   # IEC 61260 compliant
    freqs, levels = fb.leq(signal, method='fft')   # fast, rectangular bands
    print(fb.center_freqs_nominal)                 # for reports / labels
    print(fb.center_freqs_exact)                   # used internally for filters
    """

    def __init__(self, sr=44100, bands='1/3', fmin=20, fmax=20000, order=None, verbose=False):
        if bands not in _VALID_BANDS:
            raise ValueError(f"bands must be one of {_VALID_BANDS}")

        self.sr    = sr
        self.bands = bands
        self.N     = _parse_N(bands)
        self.order = order if order is not None else _DEFAULT_ORDER[self.N]

        # Band edge: f_lo = f_c / edge,  f_hi = f_c × edge
        self._edge = _G ** (1 / (2 * self.N))

        self.center_freqs_exact, self.center_freqs_nominal = \
            self._compute_center_freqs(fmin, fmax)

        self._groups = self._build_filters()
        if verbose:  # resumen de grupos de decimacion, solo para depurar
            self._print_summary()

    # ── Frequency generation ──────────────────────────────────────────────────

    def _compute_center_freqs(self, fmin, fmax):
        N = self.N
        exact   = []
        nominal = []
        for x in range(-6 * N - 1, 5 * N + 2):
            # IEC 61260-1 §5.4: b impar -> x/b ; b par -> (2x+1)/(2b)
            e    = x / N if N % 2 else (2 * x + 1) / (2 * N)
            fe   = 1000.0 * _G ** e
            fn   = _to_nominal(fe)
            # Keep only bands whose nominal falls within [fmin, fmax]
            if fmin * 0.99 <= fn <= fmax * 1.01:
                exact.append(fe)
                nominal.append(fn)

        return exact, nominal

    # ── Filter design ─────────────────────────────────────────────────────────

    def _build_filters(self):
        groups   = []
        assigned = set()
        pairs    = list(zip(self.center_freqs_nominal, self.center_freqs_exact))

        for max_fc, dec_stages in (_GROUPS_OCTAVE if self.N == 1 else _GROUPS):
            sr_work = self.sr
            for d in dec_stages:
                sr_work = sr_work // d
            nyquist = sr_work / 2

            pairs_here = [(fn, fe) for fn, fe in pairs
                          if fn <= max_fc and fn not in assigned]
            if not pairs_here:
                continue

            filters = {}
            for f_nom, f_exact in pairs_here:
                f_lo = f_exact / self._edge
                f_hi = min(f_exact * self._edge, nyquist * 0.95)
                sos  = butter(self.order, [f_lo, f_hi],
                              btype='bandpass', fs=sr_work, output='sos')
                filters[f_nom] = sos
                assigned.add(f_nom)

            groups.append({
                'dec_stages': dec_stages,
                'sr_work':    sr_work,
                'freqs':      [fn for fn, _ in pairs_here],
                'filters':    filters,
            })

        return groups

    # ── Decimation ────────────────────────────────────────────────────────────

    @staticmethod
    def _decimate(signal, stages):
        sig = signal.astype(np.float64)
        for q in stages:
            sig = _scipy_decimate(sig, q, zero_phase=True)
        return sig

    # ── Leq IIR ───────────────────────────────────────────────────────────────

    def _leq_iir(self, signal, p_ref):
        idx    = {fc: i for i, fc in enumerate(self.center_freqs_nominal)}
        levels = np.full(len(self.center_freqs_nominal), np.nan)

        for group in self._groups:
            sig_dec = self._decimate(signal, group['dec_stages'])
            for f_nom in group['freqs']:
                filtered = sosfilt(group['filters'][f_nom], sig_dec)
                # ponytail: sosfilt (1 pasada; filtfilt elevaria |H| al cuadrado y violaria la
                # Tabla 1 clase 1). Se descarta el transitorio (~10/B s, tope: mitad de la senal).
                B        = f_nom * (self._edge - 1 / self._edge)
                n_skip   = min(int(10 * group['sr_work'] / B), len(filtered) // 2)
                filtered = filtered[n_skip:]
                rms                = np.sqrt(np.mean(filtered ** 2))
                levels[idx[f_nom]] = 20 * np.log10(rms / p_ref + 1e-12)

        return levels

    # ── Leq FFT ───────────────────────────────────────────────────────────────

    def _leq_fft(self, signal, p_ref):
        sig  = signal.astype(np.float64)
        N    = len(sig)
        X    = np.fft.rfft(sig)
        fbin = np.fft.rfftfreq(N, d=1.0 / self.sr)

        # One-sided power via Parseval
        power        = np.abs(X) ** 2 / N ** 2
        power[1:-1] *= 2

        levels = np.full(len(self.center_freqs_nominal), np.nan)
        for i, f_exact in enumerate(self.center_freqs_exact):
            f_lo      = f_exact / self._edge
            f_hi      = f_exact * self._edge
            mask      = (fbin >= f_lo) & (fbin < f_hi)
            rms       = np.sqrt(np.sum(power[mask]))
            levels[i] = 20 * np.log10(rms / p_ref + 1e-12)

        return levels

    # ── Public API ────────────────────────────────────────────────────────────

    def filter_bands(self, signal, zero_phase=False):
        """
        Filtra la senal banda por banda en el dominio temporal (no colapsa a Leq),
        con la misma decimacion escalonada y los mismos filtros que leq().
        zero_phase=True: sosfiltfilt (fase cero, disponible pero sin uso).
        zero_phase=False (default): sosfilt de una pasada, SIN descartar el transitorio (para IR).

        Returns
        -------
        dict {freq_nominal: (senal_filtrada, sr_usado)}
        """
        filt = sosfiltfilt if zero_phase else sosfilt
        out = {}
        for group in self._groups:
            sig_dec = self._decimate(signal, group['dec_stages'])
            for f_nom in group['freqs']:
                out[f_nom] = (filt(group['filters'][f_nom], sig_dec), group['sr_work'])
        return out

    def leq(self, signal, p_ref=20e-6, method='iir'):
        """
        Computes Leq per band for a 1D signal.

        Parameters
        ----------
        signal : np.ndarray   1D audio signal
                              In Pa (after MicArray.to_spl()) → dB SPL
                              In FS units → use p_ref=1.0 for dBFS
        p_ref  : float        reference value (default: 20e-6 Pa)
        method : str          'iir' — IEC 61260 compliant, exacto (default)
                              'fft' — rectangular bands, rápido

        Returns
        -------
        freqs  : np.ndarray   nominal center frequencies in Hz  (n_bands,)
        levels : np.ndarray   Leq per band in dB                (n_bands,)
        """
        if method == 'iir':
            levels = self._leq_iir(signal, p_ref)
        elif method == 'fft':
            levels = self._leq_fft(signal, p_ref)
        else:
            raise ValueError("method must be 'iir' or 'fft'")

        return np.array(self.center_freqs_nominal, dtype=float), levels

    def leq_global(self, signal, p_ref=20e-6, method='iir'):
        """Global broadband Leq by energy summation across all bands."""
        _, levels = self.leq(signal, p_ref=p_ref, method=method)
        return 10 * np.log10(np.sum(10 ** (levels / 10)))

    # ── Display ───────────────────────────────────────────────────────────────

    def _print_summary(self):
        n = len(self.center_freqs_nominal)
        print(f"FilterBank — {self.bands} octava  |  {n} bandas"
              f"  |  orden {self.order}  |  sr {self.sr} Hz\n")
        for g in self._groups:
            factor = int(np.prod(g['dec_stages'])) if g['dec_stages'] else 1
            print(f"  {g['freqs'][0]:>8} – {g['freqs'][-1]:>7} Hz  (nominal)"
                  f"  |  sr_work = {g['sr_work']:>6} Hz  (÷{factor:>3})"
                  f"  |  {len(g['freqs'])} bandas")
        print()

    def __repr__(self):
        fn = self.center_freqs_nominal
        return (f"FilterBank(bands='{self.bands}', sr={self.sr}, order={self.order}, "
                f"n_bands={len(fn)}, fmin={fn[0]}, fmax={fn[-1]})")


def margenes_mascara_octava(fb, dur=3.0):
    """Margen [dB] a la mascara clase 1 (MASCARA_C1) de cada octava de fb, medido con tonos puros a traves de
    toda la cadena (decimacion + filtro + leq). Devuelve {fc: (margen minimo, frecuencia critica)}; < 0 = viola."""
    out = {}
    for i, fc in enumerate(fb.center_freqs_nominal):
        peor = (np.inf, None)
        for e, lo, hi in MASCARA_C1:
            for f in (fc * _G ** e, fc / _G ** e):
                if f > 0.45 * fb.sr or f < 5:
                    continue
                t = np.arange(int(dur * fb.sr)) / fb.sr
                a = -fb.leq(np.sqrt(2) * np.sin(2 * np.pi * f * t), p_ref=1.0)[1][i]
                peor = min(peor, (min(a - lo, hi - a), round(f)))
        out[fc] = peor
    return out


if __name__ == "__main__":  # self-check: ninguna octava 125-8k se sale de la mascara clase 1 (48 kHz)
    for sr in (48000, 44100):
        for fc, (m, f) in margenes_mascara_octava(FilterBank(sr=sr, bands='1/1', fmin=125, fmax=8000)).items():
            assert m >= 0, f"octava {fc} Hz (sr {sr}) viola la mascara en {f} Hz ({m:.2f} dB)"
    print("OK: octavas 125-8k dentro de la mascara clase 1")
