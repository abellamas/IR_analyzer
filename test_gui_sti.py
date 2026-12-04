"""La GUI construye la ventana sin errores (sin mainloop), arma la grilla única del paso 1 con 3 equipos, verifica "Asignar a todos",
"Asignar calibraciones..." y la asignación por nombre. Uso: python test_gui_sti.py   (con el .venv de IR_analyzer)"""
import numpy as np
import gui
import sti_lote


def test_asignar_por_nombre():
    f = ["med_sector_A_toma_1_mic_1_IR.wav", "med_sector_A_toma_2_mic_1_IR.wav", "med_sector_A_toma_1_mic_10_IR.wav", "otro.wav",
         "calibracion_mic_1.wav", "svan_tono_calibracion.WAV"]
    a, sin = sti_lote.asignar_por_nombre(f, ["mic_1", "mic_10", "svan"])
    assert [len(a[n]) for n in ("mic_1", "mic_10", "svan")] == [3, 1, 1] and sin == ["otro.wav"], (a, sin)
    a, sin = sti_lote.asignar_por_nombre(["x_MIC_1.wav", "mic_1_y_mic_10.wav"], ["mic_1", "mic_10"])   # sin mayúsculas; gana el más largo
    assert a == {"mic_1": ["x_MIC_1.wav"], "mic_10": ["mic_1_y_mic_10.wav"]} and not sin


def test_gui_construye_y_asigna():
    app = gui.App()
    try:
        app.update_idletasks()
        assert app._PASOS == ["Paso 1 de 3: Equipos y mediciones", "Paso 2 de 3: Señal y ruido", "Paso 3 de 3: Resultados STI"]
        assert len(app.w_pages) == 3 and app.w_paso == 0
        assert app.w_equipos == [] and app.w_arch == {}  # nada precargado
        app._w_medir = lambda eq=None: None                # no medir tonos inexistentes
        app.w_n.set(3); app._w_cambiar_n()                  # "Cargar equipamiento" arma 3 filas
        assert len(app.w_equipos) == 3 and len(app.w_hoja.grid_slaves(column=0)) == 4   # encabezado + 3

        # Asignar calibraciones: 2 tonos en 3 filas sin nombre, la 3.a queda libre; el nombre vacío se completa con la etiqueta
        app._w_asignar_tonos(["x/calibracion_mic_10.wav", "x/calibracion_mic_2.wav"])   # orden natural: mic_2 primero
        assert [e.nombre for e in app.w_equipos] == ["mic_2", "mic_10", ""] and not app.w_equipos[2].tono
        app._w_asignar_tonos(["x/calibracion_mic_3.wav", "x/otro.wav"])   # 1 fila sin nombre: entra 1 y sobra 1
        assert app.w_equipos[2].nombre == "mic_3" and app.w_equipos[2].tono.endswith("calibracion_mic_3.wav")
        app._w_asignar_tonos(["x/calibracion_mic_10_nuevo.wav"])   # por nombre a una fila ya nombrada
        assert app.w_equipos[1].tono.endswith("calibracion_mic_10_nuevo.wav")

        for e, n in zip(app.w_equipos, ("mic_1", "mic_2", "svan")):
            e.nombre = n
        app.w_sec.set("A")
        app._w_dibujar_equipos()
        assert len(app.w_hoja.grid_slaves(column=0)) == 4  # encabezado + 3 filas
        assert all(len(app.w_hoja.grid_slaves(column=c)) == 4 for c in (10, 12, 14))  # IR, Señal y Ruido en la misma grilla
        assert len(app.w_hoja.grid_slaves(column=1)) == 1   # línea vertical con rowspan sobre todas las filas
        nd, orig_d = [], app._w_dibujar_equipos
        app._w_dibujar_equipos = lambda: nd.append(1) or orig_d()
        app._w_agregar("ir", app.w_equipos[0], ["a/med_sector_A_toma_1_mic_1_IR.wav", "a/med_sector_A_toma_2_mic_1_IR.wav"])
        app._w_agregar("ir", app.w_equipos[0], ["a/med_sector_A_toma_2_mic_1_IR.wav"])   # no duplica
        assert len(app._w_a(app.w_equipos[0])["ir"]) == 2 and not nd   # cargar archivos no redibuja la grilla
        assert app.w_cel[(id(app.w_equipos[0]), "ir")][0].cget("text") == "2 archivos"
        app._w_calc_ls = app._w_calc_ln = lambda: None   # sin threads
        app._w_ir_paso(1); app._w_ir_paso(0)   # ir al paso 2 y volver no redibuja
        assert not nd
        app._w_limpiar_col("ir")   # tacho del encabezado: todas las filas sin IR
        assert not any(app._w_a(e)["ir"] for e in app.w_equipos) and not nd
        assert all(app.w_cel[(id(e), "ir")][0].cget("text") == "0 archivos" for e in app.w_equipos)
        app._w_dibujar_equipos = orig_d
        app._w_agregar("ir", app.w_equipos[0], ["a/med_sector_A_toma_1_mic_1_IR.wav", "a/med_sector_A_toma_2_mic_1_IR.wav"])
        app._w_cargar_lotes("ir", ["a/med_sector_A_toma_3_mic_1_IR.wav", "a/med_sector_A_toma_1_mic_2_IR.wav", "a/med_sector_A_toma_1_mic_10_IR.wav"])
        assert len(app._w_a(app.w_equipos[0])["ir"]) == 3 and len(app._w_a(app.w_equipos[1])["ir"]) == 1   # mic_10 no es mic_1 ni mic_2
        app._w_cargar_senal("unica", paths=["a/señal_sector_A_svan.wav"], equipo="svan")   # Única: los mismos a todas las filas
        assert all(len(app._w_a(e)["senal"]) == 1 for e in app.w_equipos)
        assert app._w_a(app.w_equipos[0])["senal"] == app._w_a(app.w_equipos[2])["senal"]
        assert list(app.w_asign["senal"].values()) == ["svan"]  # una entrada por archivo unico
        app._w_cargar_ruido(modo="unica", paths=["a/ruido_svan.wav"], equipo="svan")   # ruido: misma logica
        assert list(app.w_asign["ruido"].values()) == ["svan"] and len(app._w_a(app.w_equipos[0])["ruido"]) == 1
        app._w_limpiar("senal", app.w_equipos[1])
        assert len(app._w_a(app.w_equipos[1])["senal"]) == 0 and len(app.w_asign["senal"]) == 1
        # tabla de ruido del paso 2: ruido único = una sola fila "Todos"; independiente = una fila por mic
        pos = {("A", e.nombre): None for e in app.w_equipos}
        app.w_ls, app.w_ln = dict(pos=pos), {e.nombre: np.ones(7) for e in app.w_equipos}
        app._w_mostrar_ln()
        assert [app.w_tln.item(i, "text") for i in app.w_tln.get_children()] == ["Todos"]
        app._w_limpiar("ruido", app.w_equipos[0])   # invalida los resultados
        app.w_ls, app.w_ln = dict(pos=pos), {e.nombre: np.ones(7) for e in app.w_equipos}
        app._w_mostrar_ln()
        assert len(app.w_tln.get_children()) == 2 and app.w_tln.item(app.w_tln.get_children()[0], "text") == "mic_1"
        # fila "Promedio sector": la media energética de Ls(P) coincide con Ls_grupo (0,01 dB)
        lg = np.full(7, 70.0)
        p2 = {("A", n): dict(ls=lg + c, ls_grupo=lg, metodo=gui.sti_lote.M_PROM, lsweep=None, ref=None, corr=c)
              for n, c in (("mic_1", np.full(7, 1.0)), ("mic_2", 10 * np.log10(2 - 10 ** 0.1) * np.ones(7)))}
        app.w_ls, app.w_ln = dict(pos=p2), None
        app._w_mostrar_ls()
        ult = app.w_tls.get_children()[-1]
        assert app.w_tls.item(ult, "text") == "Promedio sector" and abs(float(app.w_tls.item(ult, "values")[0]) - 70.0) <= 0.05
        # paso 2: tabla SNR (tercera, debajo de ruido) con la forma de la de ruido; gráfico de barras con 7 valores
        for d in p2.values():
            d["ln"] = lg - 20
        app.w_ls, app.w_ln = dict(pos=p2), {n: lg - 20 for _, n in p2}
        app._w_mostrar_snr()
        assert str(app.w_tsnr).startswith(str(app.w_pages[1])) and not str(app.w_tsnr).startswith(str(app.w_pages[2]))
        ids = app.w_tsnr.get_children()
        assert [app.w_tsnr.item(i, "text") for i in ids] == ["Sector"]   # mismo Ln: ruido único
        assert all(abs(float(a) - 20) < 0.05 for a in app.w_tsnr.item(ids[0], "values")[:7])
        p2[("A", "mic_2")]["ln"] = lg - 10   # ruido independiente: una fila por mic y el promedio
        app._w_mostrar_snr()
        assert [app.w_tsnr.item(i, "text") for i in app.w_tsnr.get_children()] == ["mic_1", "mic_2", "Promedio sector"]
        assert len(gui.fig_espectro([60, 61, 62, 63, 64, 65, 66], "SNR [dB]").axes[0].patches) == 7
        ids = app.w_tsnr.get_children()
        assert app._w_nombre(app.w_tsnr, ids[0]) == "SNR_mic_1" and app._w_fig_fila(app.w_tsnr, ids[0], "SNR [dB]", (3.5, 2.3)) is not None
        w = app._w_modal(app.w_tsnr, ids[0], "SNR [dB]")   # ventana no modal con barra y Guardar
        app.update()
        assert w.grab_current() is None and w.title() == "SNR_mic_1"   # no bloquea la GUI
        app.w_tsnr.selection_set(ids[1]); app.update()                  # elegir otra fila actualiza la ventana
        assert w.title() == "SNR_mic_2" and app._w_modal(app.w_tsnr, ids[1], "SNR [dB]") is w   # una sola ventana
        w.destroy()
    finally:
        app.destroy()


def test_unica_independientes():
    app = gui.App()
    try:
        app._w_medir = lambda eq=None: None
        app.w_n.set(3); app._w_cambiar_n()
        for e, n in zip(app.w_equipos, ("mic_1", "mic_2", "mic_10")):
            e.nombre = n
        app.w_sec.set("A"); app._w_dibujar_equipos()
        app._w_cargar_senal("unica", paths=["a/s1.wav", "a/s2.wav"], equipo="mic_1")
        assert all(app._w_a(e)["senal"] == app._w_a(app.w_equipos[0])["senal"] and len(app._w_a(e)["senal"]) == 2 for e in app.w_equipos)
        for e in app.w_equipos:
            app._w_limpiar("senal", e)
        f = ["a/med_sector_A_toma_1_mic_1.wav", "a/med_sector_A_toma_1_mic_2.wav"]
        app._w_cargar_senal("ind", paths=f)
        assert [len(app._w_a(e)["senal"]) for e in app.w_equipos] == [1, 1, 0]
        assert app._w_a(app.w_equipos[0])["senal"] != app._w_a(app.w_equipos[1])["senal"]
        app._w_cargar_ruido(modo="ind", paths=["a/ruido_mic_10.wav"])   # ruido independiente por nombre
        assert len(app._w_a(app.w_equipos[2])["ruido"]) == 1
    finally:
        app.destroy()


def test_resultados_jerarquicos():
    """Sector A, 2 mics, 2 tomas cada uno: filas Media y σ (ddof=1) por banda en mic y sector; hover MTI sin gráfico en σ."""
    B = sti_lote.B
    v = {("mic_1", "1"): .2, ("mic_1", "2"): .4, ("mic_2", "1"): .5, ("mic_2", "2"): .9}
    from compute_sti import alcons, sti_female
    mk = lambda x: {b: x + .01 * i for i, b in enumerate(B)}
    res = [dict(sector="A", mic=m, toma=t, sti=x, sti0=x + .05, mti=mk(x), mti0={b: x + .05 for b in B},
                sti_f=sti_female(mk(x)), sti0_f=sti_female({b: x + .05 for b in B}), alcons=alcons(x)) for (m, t), x in v.items()]
    app = gui.App()
    try:
        app.w_ls = dict(sector="A")
        app._w_mostrar(dict(res=res))
        t = app.w_tr
        top = t.get_children()
        assert [t.item(i, "text") for i in top] == ["Sector A", "Sin ruido (STI₀)"] and not any(t.item(i, "open") for i in top)
        assert t.cget("columns") == ("male", "female", "alcons", "125", "250", "500", "1k", "2k", "4k", "8k")
        assert [t.heading(c, "text") for c in t.cget("columns")[:4]] == ["Male", "Female", "[%]", "125"]
        hs = t.get_children(top[0])
        assert [t.item(i, "text") for i in hs] == ["mic_1", "mic_2", "Media", "σ"]
        m1 = np.array([.3, .7])
        sd_sec = np.std(m1, ddof=1)
        fm = lambda x: sti_lote.fmt(x)
        assert t.item(hs[0], "values")[0] == fm(.3) and t.item(hs[2], "values")[0] == fm(.5)
        assert t.item(hs[3], "values")[0] == fm(sd_sec) and t.item(hs[3], "values")[5] == fm(sd_sec)   # σ del sector, STI y banda 500
        # Female y ALcons (media de las 2 tomas de mic_1 = media aritmética) contra compute_sti directo
        f1 = np.mean([sti_female(mk(.2)), sti_female(mk(.4))])
        a1 = np.mean([alcons(.2), alcons(.4)])
        assert t.item(hs[0], "values")[1] == fm(f1) and t.item(hs[0], "values")[2] == f"{a1:.1f}".replace(".", ",")
        n1 = t.get_children(hs[0])
        assert [t.item(i, "text") for i in n1] == ["Toma 1", "Toma 2", "Media", "σ"]
        assert t.item(n1[3], "values")[0] == fm(np.std([.2, .4], ddof=1)) and t.item(n1[3], "values")[1] == fm(np.std([.2, .4], ddof=1))
        assert t.item(t.get_children(top[1])[0], "text") == "mic_1"   # misma jerarquía sin ruido
        assert t.item(t.get_children(top[1])[2], "values")[0] == fm(.5 + .05)
        # hover: la fila del mic y las tomas tienen gráfico; σ no
        assert hs[0] in app.w_hv_datos and n1[0] in app.w_hv_datos and n1[3] not in app.w_hv_datos and hs[3] not in app.w_hv_datos
        assert app.w_hv_datos[n1[0]][2] is None and len(app.w_hv_datos[hs[0]][2]) == 7
        f = app._w_fig_fila(t, hs[0], "MTI", (3.5, 2.3))   # figura del popup de MTI
        ax = f.axes[0]
        assert len(ax.lines) == 2 and len(ax.collections) == 1 and "MTI (STI = 0.30)" in [x.get_text() for x in ax.get_legend().get_texts()]
        assert ax.get_ylim() == (0, 1) and ax.lines[0].get_ydata()[0] == gui.UMBRAL_STI == 0.50 and ax.get_xlabel() == "Octave band [Hz]"
        assert app._w_fig_fila(t, n1[3], "MTI", (3.5, 2.3)) is None and len(app._w_fig_fila(t, n1[0], "MTI", (3.5, 2.3)).axes[0].collections) == 0
        assert app._w_nombre(t, n1[0]) == "MTI_Sector_A_mic_1_Toma_1"
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:   # guardar sin diálogos
            r = os.path.join(d, "MTI_sector_A_mic_1.png")
            gui.guardar_figura(app._w_fig_fila(t, hs[0], "MTI", (6.5, 4.2)), r)
            assert os.path.getsize(r) > 5000
        app._w_mostrar_popup(t, hs[0], "MTI", 0, 0)   # crea el popup
        app._w_mostrar_popup(t, n1[3], "MTI", 0, 0)   # σ: no cambia nada
    finally:
        app.destroy()


def test_exportar_y_recalculo():
    """Exportar a xlsx y csv sin diálogo; la casilla de enmascaramiento dispara el recálculo (procesar mockeado)."""
    import os, tempfile
    from openpyxl import load_workbook
    B = sti_lote.B
    res = [dict(sector="A", mic="mic_1", toma=str(i), ir=f"ir{i}.wav", sti=.5, sti0=.6, sti0_f=.6, sti_f=.5, alcons=5., ls=np.full(7, 60.),
                mti={b: .5 for b in B}, mti0={b: .6 for b in B}) for i in (1, 2)]
    app = gui.App()
    orig, n = sti_lote.procesar, []
    app._w_hilo = lambda trabajo, listo, btn=None: listo(trabajo())   # sin thread: no hay mainloop
    sti_lote.procesar = lambda *a, **k: n.append(a[4]) or res   # a[4] = masking
    try:
        app.w_ls, app.w_ln = dict(sector="A", filas=[], pos={}), {"mic_1": np.ones(7)}
        app._w_ir_paso(2)   # entrar al paso 3 calcula solo
        assert "STIr" in app.w_met3.cget("text") and app.w_met3.cget("text").endswith("umbral de audición")
        assert n == [True] and app.w_out["masking"] is True and len(app.w_tr.get_children()) == 2
        app._w_ir_paso(1); app._w_ir_paso(2)   # sin cambios: no recalcula
        app.w_masking_cb.invoke()               # casilla desmarcada: recalcula
        assert n == [True, False] and app.w_out["masking"] is False and not app.w_met3.cget("text").endswith("audición")
        with tempfile.TemporaryDirectory() as d:
            for ext in ("xlsx", "csv"):
                r = os.path.join(d, "STI_sector_A." + ext)
                app._w_escribir(r)
                assert os.path.getsize(r) > 0
            ws = load_workbook(os.path.join(d, "STI_sector_A.xlsx")).active
            assert ws.max_row == 3 and ws.max_column == len(sti_lote._CAB_GUI)
            assert len(open(os.path.join(d, "STI_sector_A.csv"), encoding="utf-8").readlines()) == 3
    finally:
        sti_lote.procesar = orig
        app.destroy()


def test_borrar_equipo():
    app = gui.App()
    try:
        app.w_n.set(3); app._w_cambiar_n()
        e = app.w_equipos[1]
        app._w_borrar_equipo(e)
        assert len(app.w_equipos) == 2 and all(q is not e for q in app.w_equipos) and app.w_n.get() == 2
    finally:
        app.destroy()


if __name__ == "__main__":
    test_borrar_equipo()
    test_exportar_y_recalculo()
    test_asignar_por_nombre()
    test_resultados_jerarquicos()
    test_unica_independientes()
    test_gui_construye_y_asigna()
    print("ok")
