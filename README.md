# IR Analyzer

Software en Python con interfaz gráfica para obtener respuestas al impulso por barrido sinusoidal logarítmico y calcular a partir de ellas el **Índice de Transmisión del Habla (STI)**, el **ALcons** y el **tiempo de reverberación**. Se desarrolló para el TP 4 de Instrumentos y Mediciones Acústicas (UNTREF, 2026 1C), donde se evaluó el sistema de avisos de emergencia del Hipódromo Argentino de Palermo.

> **Versión beta.** El motor de STI está validado contra EASERA y Aurora (ver más abajo), pero la interfaz todavía tiene rutas y supuestos propios del TP 4. Ver [Pendientes](#pendientes).

## Descarga

En [Releases](https://github.com/abellamas/IR_analyzer/releases) está `IR_Analyzer.exe`, un ejecutable único para Windows de 64 bits que no necesita Python. La primera apertura tarda unos 30 s porque el ejecutable se descomprime. Al ser un ejecutable sin firma digital, Windows SmartScreen puede mostrar un aviso la primera vez: *Más información → Ejecutar de todas formas*. La configuración se guarda en `%APPDATA%\IR_analyzer`.

Para correrlo desde el código:

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python gui.py
```

## Funciones

La ventana tiene cuatro pestañas.

| Pestaña | Qué hace |
|---|---|
| **Extraer IR** | Deconvoluciona grabaciones de barrido con su filtro inverso (método de Farina) y guarda las respuestas al impulso en WAV. |
| **STI** | Asistente de 5 pasos por sector: 1) equipos y calibración, 2) mediciones (IR), 3) señal, 4) ruido de fondo, 5) procesar. Muestra STI, ALcons y MTI por posición y por sector, y exporta a Excel o CSV. |
| **TR** | EDT, T20 y T30 por banda de octava o de tercio de octava, con curvas de decaimiento. |
| **Validación** | Compara los resultados con un export de texto de Aurora, con el criterio de la diferencia apenas perceptible (JND). |

## Métodos de cálculo

**Respuesta al impulso.** Con un barrido logarítmico $x(t)$ y su filtro inverso $x_\mathrm{inv}(t)$, la respuesta al impulso es $h(t) = y(t) * x_\mathrm{inv}(t)$ (Farina, 2000). Los productos de distorsión armónica quedan separados en tiempos negativos y no contaminan la parte lineal.

**Filtros.** Banco de octavas de 125 Hz a 8 kHz, y de tercios para TR, que cumple la clase 1 de la norma IEC 61260-1.

**Calibración.** Cada equipo se calibra con un tono de 94 dB a 1 kHz. El registro se filtra en el tercio de 1 kHz y su nivel respecto del fondo de escala da una constante $K$ propia de cada micrófono, que lleva los registros a dB SPL.

**STI.** Se usa el método indirecto de la norma IEC 60268-16, ed. 3 (STI revisado, STIr):

1. En cada octava se estima el punto de cruce entre el decaimiento y el ruido de la medición con el método de Lundeby, y la IR se trunca allí para que el ruido propio de la medición no se compute como degradación del canal.
2. La MTF de cada octava se calcula para las 14 frecuencias de modulación, de 0,63 a 12,5 Hz, con la integral de Schroeder:
   $m_k(F) = \left|\int h_k^2(t)\,e^{-j2\pi F t}dt\right| / \int h_k^2(t)\,dt$.
3. La relación señal a ruido de cada octava, a partir de los niveles de señal $L_s$ y de ruido $L_n$ en dB SPL, reduce la MTF con el factor $1/(1+10^{-\mathrm{SNR}_k/10})$.
4. Se aplican el enmascaramiento de la octava inferior, con $amdB$ dependiente del nivel, y el umbral absoluto de recepción $ART_k$, según la norma.
5. $\mathrm{TI} = (\mathrm{SNR_{eff}} + 15)/30$, recortado a ±15 dB. MTI es el promedio de los 14 TI de cada octava.
6. $\mathrm{STI} = \sum \alpha_k\,\mathrm{MTI}_k - \sum \beta_k \sqrt{\mathrm{MTI}_k\,\mathrm{MTI}_{k+1}}$, con los pesos α y β masculinos. La versión femenina no usa la octava de 125 Hz y tiene sus propios pesos.

Se informa el STI con ruido, que es la condición de uso, y sin ruido, que corresponde solo al sistema y al recinto, para voz masculina y femenina.

**ALcons.** Se estima a partir del STI con la relación empírica de Farina (2001): $\mathrm{ALcons}\,[\%] \approx 170{,}5405\,e^{-5{,}419\,\mathrm{STI}}$.

**TR.** Integral de Schroeder sobre la envolvente de Hilbert, truncada en el cruce de Lundeby y con compensación del piso de ruido. EDT, T20 y T30 se calculan por regresión lineal en los tramos de 0 a −10, −5 a −25 y −5 a −35 dB.

## Validación

**Contra EASERA.** Se compararon 12 posiciones del TP 4: tres por sector en las gradas A, B y C y tres en la planta, con la toma 1. En ambos programas se cargaron los mismos niveles de señal y de ruido.

| Magnitud | Diferencia media | Diferencia máxima, en valor absoluto |
|---|---|---|
| STI masculino | −0,004 | 0,017 |
| STI femenino | −0,003 | 0,015 |
| MTI, de 500 Hz a 8 kHz | — | ≤ 0,04 |
| MTI, en 125 y 250 Hz | — | hasta 0,15 |

| STI masculino | STI femenino | MTI por octava |
|---|---|---|
| ![STI masculino](docs/validacion/easera_male.png) | ![STI femenino](docs/validacion/easera_female.png) | ![MTI](docs/validacion/easera_mti.png) |

Las diferencias máximas de STI quedan por debajo del 3 % del índice y por debajo de la JND de 0,03. Las diferencias mayores en 125 y 250 Hz aparecen en posiciones con relación señal a ruido negativa, donde pequeñas diferencias de implementación pesan mucho. Como esas bandas tienen poco peso, no cambian el STI final.

**Contra Aurora 5.0 y EASERA en una misma IR**, la del sector A, toma 1, micrófono 1, con corrección por ruido y sin enmascaramiento:

| Programa | STI masculino |
|---|---|
| IR Analyzer | 0,607 |
| Aurora 5.0 | 0,607 |
| EASERA | 0,606 |

**Caso analítico** (`test_compute_sti.py`): con una IR exponencial ideal el programa da STI 0,585 contra 0,588 teórico, y MTI de 1 kHz de 0,588 contra 0,588 teórico.

### Validación a futuro

La validación actual alcanza para el TP 4, pero tiene huecos que conviene cerrar antes de usar el programa en otros proyectos.

**Limitaciones de lo hecho hasta ahora**

- **Un solo recinto.** Todas las IR son del hipódromo: un recinto abierto, con poca reverberación y siempre la misma cadena de medición. Falta probar recintos cerrados con TR alto, donde la degradación temporal pesa mucho más.
- **Contra Aurora, una sola IR** y sin enmascaramiento.
- **STI femenino de EASERA.** En una prueba anterior EASERA dio el STI femenino igual al masculino, lo que es sospechoso. Por eso la coincidencia en el STI femenino tiene menos peso que en el masculino.
- **Graves con SNR negativa.** En 125 y 250 Hz quedan diferencias de MTI de hasta 0,15 que no cambian el STI, pero no se sabe cuál de los dos programas está bien.
- **TR sin validar.** No se comparó con otro software, y su test falla con una IR sintética sin ruido.
- **Método directo.** No hay comparación contra un medidor de STIPA en el lugar.

**Próximos pasos, de mayor a menor rendimiento**

1. **Casos sintéticos con solución cerrada.** Con IR exponenciales de distintos T y distintas SNR, la MTF tiene fórmula exacta: $m(F) = \left[1+\left(2\pi F\,T/13{,}8\right)^2\right]^{-1/2}\cdot\left[1+10^{-\mathrm{SNR}/10}\right]^{-1}$. Habría que sumarlos a los tests, cubriendo voz masculina y femenina, con y sin enmascaramiento.
2. **Otro recinto contra Aurora y EASERA:** IR de un recinto cerrado, por ejemplo un aula con TR de alrededor de 1 s, en 5 a 10 posiciones, con enmascaramiento.
3. **Revisar el STI femenino** con la versión actual de EASERA y con Aurora.
4. **Validar el TR** contra EASERA o Aurora con las mismas IR, y agregar un respaldo para el caso sin piso de ruido.
5. **Comparar con el método directo** midiendo con un medidor de STIPA en algunas posiciones.

## Archivos

| Archivo | Contenido |
|---|---|
| `gui.py` | Interfaz Tkinter |
| `compute_ir.py` | Deconvolución y extracción de la IR |
| `compute_sti.py` | MTF, enmascaramiento, umbral, STI y ALcons |
| `compute_tr.py` | Lundeby, Schroeder, EDT, T20 y T30 |
| `filterbank.py` | Filtros de octava y de tercio |
| `niveles.py` | Calibración y niveles por octava |
| `sti_lote.py` | Lógica del asistente de STI sin interfaz, para procesamiento por lotes |
| `validar.py` | Lectura de exports de Aurora y comparación por JND |
| `test_*.py` | Pruebas: `python test_compute_sti.py` |

## Pendientes

- **Rutas del TP 4.** `sti_lote.py` tiene rutas por defecto de las mediciones del TP 4 y la convención de nombres `med_sector_<S>_toma_<n>_mic_<m>.wav`. En otra PC esas rutas no existen y hay que elegir las carpetas a mano. Habría que pasarlas a la configuración y generalizar los nombres.
- **Ajuste espacial por barrido.** La señal de cada posición se obtiene sumándole a la del sector la diferencia entre el barrido de esa posición y la media del sector. Esa metodología es propia del TP 4. Falta explicarla dentro de la GUI y evaluar si conviene que sea opcional.
- **TR con IR sintéticas sin ruido.** En `test_compute_tr.py`, Lundeby no encuentra el piso de ruido en algunas bandas de una IR sintética ideal y el T30 da NaN. Con IR medidas funciona. Falta un camino de respaldo para el caso sin ruido.
- **Método directo y STIPA**, con señal de prueba modulada: no están implementados.
- **Distorsión armónica.** El cálculo de HD2, HD3 y THD por octava con el método de Farina se hizo con scripts aparte del TP 4. Falta integrarlo a la GUI.
- **Incertidumbre.** La propagación de incertidumbre del STI se hizo fuera del programa. Falta integrarla.
- **Ed. 4 de la IEC 60268-16.** El cálculo sigue la ed. 3. Falta revisar las diferencias con la ed. 4 (2011) y la ed. 5 (2020).
- **Textos.** Las figuras de la GUI están en inglés y la interfaz en español. Falta unificar el idioma.
- **Firma del ejecutable.** El `.exe` no está firmado, por eso aparece el aviso de SmartScreen.

## Compilar el ejecutable

```bash
.venv\Scripts\pip install pyinstaller
.venv\Scripts\pyinstaller --onefile --windowed --name IR_Analyzer gui.py
```

El resultado queda en `dist\IR_Analyzer.exe`.

## Autor

Abel Lamas, UNTREF.
