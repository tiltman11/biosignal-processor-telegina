"""Обработка одного канала ЭКГ. Нумерация сокращений начинается с 1."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
import config as c


def filter_signal(raw_data, fs):
    if not np.isfinite(fs) or fs <= 2*c.HIGH_HZ:
        raise ValueError("Частота дискретизации должна превышать 200 Гц")
    x = np.asarray(raw_data, dtype=float)
    if x.ndim != 1 or x.size < 3*(2*c.ORDER+1)+1 or not np.isfinite(x).all():
        raise ValueError("Нужно не менее 28 конечных чисел")
    if np.ptp(x) == 0:
        return np.zeros_like(x)
    sos = butter(c.ORDER, [c.LOW_HZ, c.HIGH_HZ], fs=fs,
                 btype="bandpass", output="sos")
    y = sosfiltfilt(sos, x)
    if not np.isfinite(y).all():
        raise ValueError("Слишком большие значения сигнала")
    return y


def detect_events(filtered_data, fs):
    x = filtered_data - np.median(filtered_data)
    scale = x.max()
    if scale <= 0:
        return []
    peaks, _ = find_peaks(x, height=c.HEIGHT*scale,
                          prominence=c.PROMINENCE*scale,
                          distance=max(1, np.ceil(fs*c.DISTANCE_S)))
    return peaks.tolist()


def extract_features(filtered_data, event_indices, fs):
    odd, even = event_indices[::2], event_indices[1::2]
    # Непарный последний пик остаётся в списке событий.
    delta = filtered_data[even] - filtered_data[odd[:len(even)]]
    return dict(odd_indices=odd, even_indices=even,
                pair_differences=delta.tolist(),
                mean_alternans=float(delta.mean()) if delta.size else None,
                mean_amplitude=float(filtered_data.mean()),
                std_amplitude=float(filtered_data.std()))


def process_biosignal(raw_signal_list, fs=c.DEFAULT_FS):
    raw = np.asarray(raw_signal_list, dtype=float)
    y = filter_signal(raw, fs)
    peaks = detect_events(y, fs)
    return dict(raw_signal=raw.tolist(), filtered_signal=y.tolist(),
                detected_events=peaks, calculated_features=extract_features(y, peaks, fs))
