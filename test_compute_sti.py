"""Self-check para compute_sti.py con senales sinteticas (sin WAVs reales)."""
import numpy as np

from compute_sti import (BANDAS_OCTAVA, amf, FRECUENCIAS_MODULACION, alcons, calcular_STI_desde_ir,
                         snr_ap_de_m, sti_desde_mtf, sti_female, ALPHA_F, BETA_F)

SR = 44100


def test_impulso_perfecto_sin_ruido_da_sti_alto():
    ir = np.zeros(SR)
    ir[0] = 1.0  # impulso puro -> MTF(F) ~ 1 para toda F
    rec = np.random.default_rng(0).normal(0, 1.0, SR)     # senal fuerte
    noise = np.random.default_rng(1).normal(0, 1e-4, SR)  # ruido muy bajo
    sti, _, _ = calcular_STI_desde_ir(ir, SR, rec, SR, noise, SR)
    assert sti > 0.9, f"esperaba STI alto con impulso perfecto y SNR alto, dio {sti}"


def test_reverb_larga_y_ruido_alto_da_sti_bajo():
    t = np.arange(SR * 2) / SR
    ir = np.exp(-t / 0.5) * np.random.default_rng(2).normal(0, 1, len(t))  # T60 ~3.5s, sala muy reverberante
    rng = np.random.default_rng(3)
    rec = rng.normal(0, 0.7, SR)
    noise = rng.normal(0, 1.2, SR)  # ruido mas fuerte que la senal -> SNR negativo
    sti, _, _ = calcular_STI_desde_ir(ir, SR, rec, SR, noise, SR)
    assert sti < 0.4, f"esperaba STI bajo con reverb larga y SNR negativo, dio {sti}"


def test_snr_ap_de_m_bordes():
    assert snr_ap_de_m(0.0) == -15.0
    assert snr_ap_de_m(1.0) == 15.0
    assert snr_ap_de_m(1.5) == 15.0
    assert -15 <= snr_ap_de_m(0.5) <= 15


def test_alcons():
    assert abs(alcons(0.5) - 170.5405 * np.exp(-2.7095)) < 1e-9


def test_calibracion_da_dbspl():
    # tono rms 0.1 (-20 dBFS) = 94 dB SPL -> offset 114 dB; el SNR no cambia
    rng = np.random.default_rng(5)
    t = np.arange(5 * SR) / SR
    cal = 0.1 * np.sqrt(2) * np.sin(2 * np.pi * 1000 * t)
    rec, noise = rng.normal(0, 0.1, 5 * SR), rng.normal(0, 0.001, 5 * SR)
    ir = np.zeros(SR)
    ir[0] = 1.0
    _, _, d0 = calcular_STI_desde_ir(ir, SR, rec, SR, noise, SR)
    _, _, d1 = calcular_STI_desde_ir(ir, SR, rec, SR, noise, SR, cal=cal, cal_sr=SR)
    assert abs(d1[1000]["Ls"] - d0[1000]["Ls"] - 114) < 0.1
    assert abs(d1[1000]["snr_medido"] - d0[1000]["snr_medido"]) < 1e-9


def test_analitico_decaimiento_exponencial():
    """Ruido blanco con decaimiento exponencial de T conocido: MTF teorica m(F)=1/sqrt(1+(2piFT/13.8)^2)."""
    sr, T = 48000, 1.0
    t = np.arange(3 * sr) / sr
    ir = np.random.default_rng(0).normal(0, 1, len(t)) * 10 ** (-3 * t / T)  # energia -60 dB en T
    rng = np.random.default_rng(1)
    rec, noise = rng.normal(0, 1.0, sr), rng.normal(0, 1e-7, sr)  # SNR altisimo
    sti, mti, _ = calcular_STI_desde_ir(ir, sr, rec, sr, noise, sr, truncate=False)
    mtf_t = {fc: {F: 1 / np.sqrt(1 + (2 * np.pi * F * T / 13.8) ** 2) for F in FRECUENCIAS_MODULACION}
             for fc in BANDAS_OCTAVA}
    sti_t, mti_t = sti_desde_mtf(mtf_t, {fc: 100.0 for fc in BANDAS_OCTAVA})
    print(f"analitico: STI {sti:.3f} teorico {sti_t:.3f} | MTI 1k {mti[1000]:.3f} teorico {mti_t[1000]:.3f}")
    assert abs(sti - sti_t) < 0.02, (sti, sti_t)
    assert abs(mti[1000] - mti_t[1000]) < 0.02, (mti[1000], mti_t[1000])


def test_masking_niveles_altos_bajan_el_sti_y_moderados_poco():
    ir = np.zeros(SR)
    ir[0] = 1.0
    rec, noise = np.random.default_rng(0).normal(0, 1.0, SR), np.random.default_rng(1).normal(0, 1e-4, SR)
    sti = lambda k, m: calcular_STI_desde_ir(ir, SR, rec, SR, noise, SR, k_db=k, masking=m)[0]
    assert sti(130, False) - sti(130, True) > 0.03   # ~120 dB SPL por banda
    assert sti(94, False) - sti(94, True) < 0.005    # ~85 dB SPL por banda


def test_masking_exige_niveles_absolutos_y_amf_escalonado():
    ir, x = np.zeros(SR), np.random.default_rng(0).normal(0, 1.0, SR)
    ir[0] = 1.0
    try:
        calcular_STI_desde_ir(ir, SR, x, SR, x * 1e-4, SR, masking=True)
        assert False, "tenia que dar error sin K"
    except ValueError:
        pass
    assert [amf(v) for v in (40, 50, 60, 70, 80, 90, 100)] == [0.0, 1e-4, 3.16e-4, 3.162e-3, 0.01, 0.0316, 0.1]


def test_ln_spl_define_el_snr():
    ir, x = np.zeros(SR), np.random.default_rng(0).normal(0, 1.0, SR)
    ir[0] = 1.0
    d = calcular_STI_desde_ir(ir, SR, x, SR, None, None, k_db=100, ln_spl=[50.0] * 7)[2]
    assert all(abs(d[fc]["snr_medido"] - (d[fc]["Ls"] - 50.0)) < 1e-9 for fc in BANDAS_OCTAVA)


def test_sti_female():
    # MTI=1 en todas las bandas -> STI = sum(alpha) - sum(beta) = 1,328 - 0,328 = 1 (normalizado por la norma)
    assert abs(sum(ALPHA_F.values()) - sum(BETA_F.values()) - 1.0) < 2e-3
    assert abs(sti_female({fc: 1.0 for fc in BANDAS_OCTAVA}) - 1.0) < 2e-3
    assert sti_female({fc: 0.0 for fc in BANDAS_OCTAVA}) == 0.0


if __name__ == "__main__":
    test_impulso_perfecto_sin_ruido_da_sti_alto()
    test_reverb_larga_y_ruido_alto_da_sti_bajo()
    test_snr_ap_de_m_bordes()
    test_alcons()
    test_calibracion_da_dbspl()
    test_analitico_decaimiento_exponencial()
    test_masking_niveles_altos_bajan_el_sti_y_moderados_poco()
    test_masking_exige_niveles_absolutos_y_amf_escalonado()
    test_ln_spl_define_el_snr()
    test_sti_female()
    print("OK")
