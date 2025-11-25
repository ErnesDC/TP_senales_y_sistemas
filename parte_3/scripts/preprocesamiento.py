"""
preprocesamiento.py
Funciones para el Ejercicio 1:
 - diseño de un filtro FIR pasa-bajos anti-alias
 - filtrado y submuestreo por factor M=8
"""

import numpy as np
import scipy.signal as sig

def design_lowpass_fir(fs, cutoff=2500.0, numtaps=401, window='hamming'):
    """
    Diseña un filtro FIR pasa-bajos usando firwin.
    fs: frecuencia de muestreo original (Hz), p.ej. 44100
    cutoff: frecuencia de corte en Hz (recomiendo <= 2750). Usamos 2500 por seguridad.
    numtaps: número de coeficientes (orden+1). 401 es una buena elección.
    window: tipo de ventana para firwin.
    Retorna: h (array de coeficientes)
    """
    nyq = fs / 2.0
    # Normalizamos cutoff con respecto a Nyquist
    return sig.firwin(numtaps, cutoff/nyq, window=window)

def apply_filter(x, h, zi=None):
    """
    Aplica el filtro FIR h sobre la señal x usando lfilter.
    Retorna la señal filtrada y la condición inicial final (si se pasa zi).
    """
    # Para evitar transitorios iniciales muy grandes podemos usar filtfilt si queremos
    # preservación de fase lineal manteniendo long impulse response,
    # pero filtfilt dobla el orden y requiere señal más larga. Usamos lfilter.
    y = sig.lfilter(h, 1.0, x)
    return y

def downsample(x, factor=8):
    """
    Submuestrea la señal tomando cada factor-ésima muestra.
    """
    return x[::factor]

def preprocesar_audio(x, fs, cutoff=2500.0, numtaps=401, M=8):
    """
    Pipeline completo:
     1) diseño FIR pasa-bajos
     2) filtrado anti-alias
     3) submuestreo por factor M

    Devuelve:
     y_ds: señal submuestreada
     fs_ds: nueva frecuencia de muestreo (fs // M si entero)
     h: coeficientes del FIR
     x_filt: señal filtrada (antes de submuestreo), útil para graficar espectrograma
    """
    h = design_lowpass_fir(fs, cutoff=cutoff, numtaps=numtaps)
    x_filt = apply_filter(x, h)
    y_ds = downsample(x_filt, factor=M)
    # Si fs no divisible por M, devolvemos float
    fs_ds = float(fs) / float(M)
    return y_ds, fs_ds, h, x_filt
