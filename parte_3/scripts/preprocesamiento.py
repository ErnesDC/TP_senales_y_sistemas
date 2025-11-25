import numpy as np
import scipy.signal as sig

#Pasabajos
def design_lowpass_fir(fs, cutoff=2500.0, numtaps=401, window='hamming'):
    nyq = fs / 2.0
    # Normaliza cutoff con respecto a Nyquist
    return sig.firwin(numtaps, cutoff/nyq, window=window)

#anti-aliasing
def apply_filter(x, h, zi=None):
    y = sig.lfilter(h, 1.0, x)
    return y

#submuestreo
def downsample(x, factor=8):
    return x[::factor]

def preprocesar_audio(x, fs, cutoff=2500.0, numtaps=401, M=8):
    h = design_lowpass_fir(fs, cutoff=cutoff, numtaps=numtaps)
    x_filt = apply_filter(x, h)
    y_ds = downsample(x_filt, factor=M)
    # Si fs no divisible por M, devuelve float
    fs_ds = float(fs) / float(M)
    return y_ds, fs_ds, h, x_filt
