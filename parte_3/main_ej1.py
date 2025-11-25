"""
main_ej1.py — Ejercicio 1 (versión final, compatible y mejorada)
Incluye:
- Carga de mp3
- Preprocesamiento (LPF FIR + submuestreo)
- Respuesta al impulso
- Polos y ceros
- Respuesta en frecuencia
- Espectrogramas antes/después
- Diagrama en bloques
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as sig
import librosa
import soundfile as sf

from scripts.preprocesamiento import preprocesar_audio

# -------------------------
# CONFIGURACIÓN
# -------------------------
AUDIO_FOLDER = "audio"
M = 8                     # submuestreo
CUTOFF = 2500.0           # Hz
NUMTAPS = 401             # FIR taps
SPECT_WIN = 1024          # espectrograma

# -------------------------
# BUSCAR ARCHIVO MP3
# -------------------------
files = [f for f in os.listdir(AUDIO_FOLDER) if f.lower().endswith(".mp3")]
if not files:
    raise FileNotFoundError("No hay .mp3 en la carpeta audio/.")

audio_file = os.path.join(AUDIO_FOLDER, files[0])
print("Usando archivo:", audio_file)

# -------------------------
# CARGA DE AUDIO
# -------------------------
x, fs = librosa.load(audio_file, sr=None, mono=True)
fs = int(fs)
print(f"Frecuencia original: {fs} Hz | Duración: {len(x)/fs:.2f} s")

# -------------------------
# PREPROCESAMIENTO
# -------------------------
y_ds, fs_ds, h, x_filt = preprocesar_audio(
    x, fs, cutoff=CUTOFF, numtaps=NUMTAPS, M=M
)
print(f"Señal submuestreada a {fs_ds:.1f} Hz | muestras: {len(y_ds)}")

# ===============================================================
# 1) RESPUESTA AL IMPULSO — COMPATIBLE CON TODAS LAS VERSIONES
# ===============================================================
plt.figure(figsize=(14,4))

markerline, stemlines, baseline = plt.stem(h)
plt.setp(markerline, markersize=4, color="b")
plt.setp(stemlines, color="b", linewidth=1)
plt.setp(baseline, color="k")

plt.title(f"Respuesta al impulso del filtro FIR (orden {len(h)-1})", fontsize=14)
plt.xlabel("Muestras n", fontsize=12)
plt.ylabel("h[n]", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ===============================================================
# 2) DIAGRAMA DE CEROS — PROFESIONAL
# ===============================================================
zeros = np.roots(h)

plt.figure(figsize=(7,7))
theta = np.linspace(0, 2*np.pi, 800)
plt.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=1.2)

plt.scatter(
    np.real(zeros),
    np.imag(zeros),
    s=12,
    color="royalblue",
    alpha=0.7,
    label="Ceros del FIR"
)

plt.title("Diagrama de ceros del filtro FIR", fontsize=14)
plt.xlabel("Parte real", fontsize=12)
plt.ylabel("Parte imaginaria", fontsize=12)
plt.axis("equal")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()

# ===============================================================
# 3) RESPUESTA EN FRECUENCIA — CLARA Y LIMPIA
# ===============================================================
w, H = sig.freqz(h, worN=4096)
freqs = w * fs / (2*np.pi)
mag_db = 20*np.log10(np.maximum(np.abs(H), 1e-12))

plt.figure(figsize=(12,5))
plt.plot(freqs, mag_db, "b", linewidth=1.2)
plt.axvline(CUTOFF, color="r", linestyle="--", linewidth=1.4, label=f"fc = {CUTOFF:.0f} Hz")

plt.title("Respuesta en frecuencia del FIR", fontsize=14)
plt.xlabel("Frecuencia [Hz]", fontsize=12)
plt.ylabel("Magnitud [dB]", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.xlim(0, fs/2)
plt.ylim(-100, 5)
plt.legend()
plt.tight_layout()
plt.show()

# ===============================================================
# 4) ESPECTROGRAMAS — PRO
# ===============================================================
f1, t1, S1 = sig.spectrogram(x, fs=fs, nperseg=SPECT_WIN, noverlap=SPECT_WIN//2)
f2, t2, S2 = sig.spectrogram(x_filt, fs=fs, nperseg=SPECT_WIN, noverlap=SPECT_WIN//2)

S1_db = 10*np.log10(np.maximum(S1, 1e-12))
S2_db = 10*np.log10(np.maximum(S2, 1e-12))

plt.figure(figsize=(15,6))

plt.subplot(1,2,1)
plt.pcolormesh(t1, f1, S1_db, shading="auto", cmap="magma")
plt.title("Espectrograma — Señal original (44100 Hz)", fontsize=14)
plt.xlabel("Tiempo [s]")
plt.ylabel("Frecuencia [Hz]")
plt.ylim(0, 6000)
plt.colorbar(label="dB")

plt.subplot(1,2,2)
plt.pcolormesh(t2, f2, S2_db, shading="auto", cmap="magma")
plt.title("Espectrograma — Señal filtrada (LPF antes del submuestreo)", fontsize=14)
plt.xlabel("Tiempo [s]")
plt.ylabel("Frecuencia [Hz]")
plt.ylim(0, 6000)
plt.colorbar(label="dB")

plt.tight_layout()
plt.show()

