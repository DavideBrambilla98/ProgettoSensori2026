import numpy as np
from scipy.signal import butter, filtfilt
import config


def apply_bandpass(data, lowcut, highcut, fs, order=4):
    """Filtro Butterworth passa-banda a fase zero (filtfilt)."""
    nyquist = 0.5 * fs
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')
    return filtfilt(b, a, data)


def moving_rms(signal, fs, window_sec):
    """Calcola l'inviluppo RMS mobile su finestra temporale in secondi."""
    win_samples = max(1, int(round(window_sec * fs)))
    kernel = np.ones(win_samples) / win_samples
    mean_sq = np.convolve(signal ** 2, kernel, mode='same')
    return np.sqrt(np.maximum(0.0, mean_sq))


def compute_hps(fft_mag):
    """Harmonic Product Spectrum (fattore 2): sovrappone 2f0 su f0."""
    fft_comp = fft_mag[::2]
    n_hps = len(fft_comp)
    hps = fft_mag.copy()
    hps[:n_hps] = fft_mag[:n_hps] * fft_comp
    return hps


def process_signals(t_raw, ax_raw, ay_raw, az_raw, mic_chunks):
    """
    Esegue l'intera pipeline DSP (SCG, PCG, FFT+HPS su finestre scorrevoli e Sensor Fusion)
    e restituisce un dizionario con tutti i risultati e i segnali intermedi.
    """
    if len(t_raw) < 100:
        raise RuntimeError("Dati insufficienti per procedere con l'analisi.")

    # Pulizia timestamp duplicati e creazione griglia uniforme a 100 Hz
    t_sec_raw = (t_raw - t_raw[0]) / 1000.0
    unique_mask = np.concatenate(([True], np.diff(t_sec_raw) > 0))
    t_sec_raw = t_sec_raw[unique_mask]
    ax_raw, ay_raw, az_raw = ax_raw[unique_mask], ay_raw[unique_mask], az_raw[unique_mask]
    mic_chunks = [mic_chunks[i] for i in range(len(mic_chunks)) if unique_mask[i]]

    t_sec = np.arange(0, t_sec_raw[-1], 1.0 / config.FS_UNIFORM)

    # --- A. Pipeline Accelerometro (SCG) ---
    ax = np.interp(t_sec, t_sec_raw, ax_raw)
    ay = np.interp(t_sec, t_sec_raw, ay_raw)
    az = np.interp(t_sec, t_sec_raw, az_raw)

    a_mag_raw = np.sqrt(ax**2 + ay**2 + az**2)
    a_mag_centered = a_mag_raw - np.mean(a_mag_raw)

    scg_impulses = apply_bandpass(a_mag_centered, config.SCG_BAND_LOW, config.SCG_BAND_HIGH, config.FS_UNIFORM)
    scg_env = moving_rms(scg_impulses, config.FS_UNIFORM, config.SCG_RMS_WIN_SEC)
    scg_filtered = apply_bandpass(scg_env, config.PCG_LOW_HZ, config.PCG_HIGH_HZ, config.FS_UNIFORM)
    scg_filtered -= np.mean(scg_filtered)

    # --- B. Pipeline Microfono (PDM / PCG) ---
    is_raw_audio = any(';' in s for s in mic_chunks[:min(20, len(mic_chunks))])

    if is_raw_audio:
        raw_audio_list = []
        for entry in mic_chunks:
            raw_audio_list.extend([float(x) for x in entry.split(';') if x.strip()])
        raw_audio = np.array(raw_audio_list, dtype=float)

        t_audio = np.linspace(t_sec_raw[0], t_sec_raw[-1], len(raw_audio))
        fs_audio = (len(raw_audio) - 1) / max(t_sec_raw[-1] - t_sec_raw[0], 1e-6)
        print(f"Modalità Audio Grezzo (~{fs_audio:.1f} Hz) -> Sincronizzato a {config.FS_UNIFORM:.0f} Hz\n")

        audio_centered = raw_audio - np.mean(raw_audio)
        high_cut_audio = min(config.PCG_AUDIO_HIGH_HZ, 0.45 * fs_audio)
        audio_bandpassed = apply_bandpass(audio_centered, config.PCG_AUDIO_LOW_HZ, high_cut_audio, fs_audio)
        pcg_env_high_fs = moving_rms(audio_bandpassed, fs_audio, config.PCG_RMS_WIN_SEC)
        pcg_env_raw = np.interp(t_sec, t_audio, pcg_env_high_fs)
    else:
        print(f"Modalità Inviluppo RMS pre-calcolato -> Sincronizzato a {config.FS_UNIFORM:.0f} Hz\n")
        mic_vals = np.array([float(x) for x in mic_chunks], dtype=float)
        pcg_env_raw = np.interp(t_sec, t_sec_raw, mic_vals)
        t_audio = t_sec
        fs_audio = config.FS_UNIFORM
        audio_centered = pcg_env_raw - np.mean(pcg_env_raw)
        audio_bandpassed = pcg_env_raw

    pcg_filtered = apply_bandpass(pcg_env_raw, config.PCG_LOW_HZ, config.PCG_HIGH_HZ, config.FS_UNIFORM)
    pcg_filtered -= np.mean(pcg_filtered)

    # --- C. Analisi Spettrale (Finestre 12s, Passo 1s, Hann, FFT, HPS) ---
    win_samples = int(config.WINDOW_SEC * config.FS_UNIFORM)
    step_samples = int(config.STEP_SEC * config.FS_UNIFORM)
    hann_win = np.hanning(win_samples)

    fft_freqs = np.fft.rfftfreq(config.N_FFT, d=1.0 / config.FS_UNIFORM)
    bpm_axis = fft_freqs * 60.0
    mask = (bpm_axis >= config.MIN_BPM) & (bpm_axis <= config.MAX_BPM)
    bpm_valid = bpm_axis[mask]

    window_centers, bpm_estimates = [], []
    scg_spectra_list, pcg_spectra_list, fused_spectra_list = [], [], []

    for start in range(0, len(scg_filtered) - win_samples + 1, step_samples):
        end = start + win_samples

        seg_scg = scg_filtered[start:end] * hann_win
        seg_pcg = pcg_filtered[start:end] * hann_win

        fft_scg_hps = compute_hps(np.abs(np.fft.rfft(seg_scg, n=config.N_FFT)))
        fft_pcg_hps = compute_hps(np.abs(np.fft.rfft(seg_pcg, n=config.N_FFT)))

        scg_h_norm = np.zeros_like(fft_scg_hps)
        pcg_h_norm = np.zeros_like(fft_pcg_hps)

        if np.max(fft_scg_hps[mask]) > 0:
            scg_h_norm[mask] = fft_scg_hps[mask] / np.max(fft_scg_hps[mask])
        if np.max(fft_pcg_hps[mask]) > 0:
            pcg_h_norm[mask] = fft_pcg_hps[mask] / np.max(fft_pcg_hps[mask])

        fft_fused_win = scg_h_norm * pcg_h_norm
        est_bpm = bpm_valid[np.argmax(fft_fused_win[mask])]

        window_centers.append(t_sec[start + win_samples // 2])
        bpm_estimates.append(est_bpm)
        scg_spectra_list.append(scg_h_norm)
        pcg_spectra_list.append(pcg_h_norm)
        fused_spectra_list.append(fft_fused_win)

    window_centers = np.array(window_centers)
    bpm_estimates = np.array(bpm_estimates)

    return {
        "t_sec": t_sec,
        "a_mag_raw": a_mag_raw,
        "scg_filtered": scg_filtered,
        "is_raw_audio": is_raw_audio,
        "t_audio": t_audio,
        "fs_audio": fs_audio,
        "audio_centered": audio_centered,
        "audio_bandpassed": audio_bandpassed,
        "pcg_env_raw": pcg_env_raw,
        "pcg_filtered": pcg_filtered,
        "bpm_axis": bpm_axis,
        "scg_norm": np.mean(scg_spectra_list, axis=0),
        "pcg_norm": np.mean(pcg_spectra_list, axis=0),
        "fft_fused": np.mean(fused_spectra_list, axis=0),
        "window_centers": window_centers,
        "bpm_estimates": bpm_estimates,
        "median_bpm": np.median(bpm_estimates),
        "std_bpm": np.std(bpm_estimates),
    }