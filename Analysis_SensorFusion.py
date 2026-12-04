import csv
import os
import time
from datetime import datetime
import serial
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ==========================================
# 1. CONFIGURAZIONE
# ==========================================
# Se CSV_FILE_PATH è impostato, legge direttamente dal file CSV.
# Se è None, avvia l'acquisizione in tempo reale dalla seriale di Arduino.
CSV_FILE_PATH = r"C:\Users\Davide\ProgettoSensori2026\raw_data_20261201_185826.csv"

SERIAL_PORT = 'COM4'                     # Porta COM di Arduino
BAUD_RATE = 115200                       # Baud rate seriale
RECORD_TIME_SEC = 60                     # Durata acquisizione da Arduino (60 s)
SAVE_RAW_CSV = True                      # Salva i dati se acquisiti da seriale
SAVE_PLOTS = True                        # Salva i grafici PNG nella cartella dello script

# Parametri di ricampionamento e analisi spettrale
FS_UNIFORM = 100.0                       # Frequenza comune di sincronizzazione (100 Hz)
WINDOW_SEC = 12.0                        # Finestra di Hann (12 s)
STEP_SEC = 1.0                           # Passo di scorrimento (1 s -> 49 finestre su 60s)
N_FFT = 8192                             # Punti FFT con zero-padding (risoluzione ~0.73 BPM)

# Bande di filtraggio (Hz) e finestre inviluppo
MIN_BPM, MAX_BPM = 45.0, 180.0
SCG_BAND_LOW, SCG_BAND_HIGH = 5.0, 25.0       # Impulsi meccanici SCG
PCG_AUDIO_LOW_HZ, PCG_AUDIO_HIGH_HZ = 20.0, 150.0  # Toni acustici S1/S2
PCG_LOW_HZ, PCG_HIGH_HZ = 0.5, 6.0            # Banda larga post-inviluppo (preserva 2f per HPS)

SCG_RMS_WIN_SEC = 0.080                  # Inviluppo RMS accelerometro: 80 ms
PCG_RMS_WIN_SEC = 0.020                  # Inviluppo RMS microfono: 20 ms

# ==========================================
# 2. FUNZIONI DI SUPPORTO E FILTRAGGIO
# ==========================================
def safe_savefig(fig, filepath, dpi=150):
    """Salva la figura in PNG in modo sicuro."""
    if SAVE_PLOTS:
        fig.savefig(filepath, dpi=dpi)
    return filepath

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

# ==========================================
# 3. ACQUISIZIONE (DA CSV O DA SERIALE)
# ==========================================
def load_from_csv(csv_path):
    """Carica i dati grezzi da un file CSV usando la libreria standard."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File CSV non trovato: '{csv_path}'")

    print(f"--> Caricamento dati da file CSV: '{csv_path}'...")
    t_raw, ax_raw, ay_raw, az_raw, mic_chunks = [], [], [], [], []

    with open(csv_path, mode='r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)  # Salta l'intestazione
        for row in reader:
            if len(row) >= 5:
                try:
                    t_raw.append(float(row[0]))
                    ax_raw.append(float(row[1]))
                    ay_raw.append(float(row[2]))
                    az_raw.append(float(row[3]))
                    mic_chunks.append(row[4].strip())
                except ValueError:
                    continue

    run_id = os.path.splitext(os.path.basename(csv_path))[0]
    print(f"--> Caricati {len(t_raw)} campioni IMU con successo.\n")
    return (np.array(t_raw), np.array(ax_raw),
            np.array(ay_raw), np.array(az_raw), mic_chunks, run_id)

def acquire_serial_data(port, baudrate, duration):
    """Acquisisce i dati in tempo reale dalla porta seriale di Arduino."""
    print(f"--> Connessione a {port} ({baudrate} baud)...")
    ser = serial.Serial(port, baudrate, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()

    timestamps, ax_list, ay_list, az_list, raw_audio_chunks = [], [], [], [], []

    print(f"--> Avvio acquisizione ({duration}s). Restare fermi con il sensore sul petto...")
    start_time = time.time()
    last_print = start_time

    while (time.time() - start_time) < duration:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            parts = line.split(',')

            if len(parts) == 5:
                t, ax, ay, az = map(float, parts[:4])
                timestamps.append(t)
                ax_list.append(ax)
                ay_list.append(ay)
                az_list.append(az)
                raw_audio_chunks.append(parts[4])

            if time.time() - last_print >= 10:
                elapsed = int(time.time() - start_time)
                print(f"    Progresso: {elapsed}/{duration} s - Campioni IMU: {len(timestamps)}")
                last_print = time.time()

        except ValueError:
            continue

    ser.close()
    print("--> Acquisizione completata.\n")

    run_id = f"raw_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if SAVE_RAW_CSV and len(timestamps) > 0:
        filename = f"{run_id}.csv"
        with open(filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_ms", "ax", "ay", "az", "mic_rms"])
            for row in zip(timestamps, ax_list, ay_list, az_list, raw_audio_chunks):
                writer.writerow(row)
        print(f"--> Dati grezzi salvati in '{filename}'.\n")

    return (np.array(timestamps), np.array(ax_list),
            np.array(ay_list), np.array(az_list), raw_audio_chunks, run_id)

# ==========================================
# 4. PIPELINE DI ELABORAZIONE E SENSOR FUSION
# ==========================================
if __name__ == "__main__":
    # Cartella di output per i grafici PNG
    out_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

    # --- A. Sorgente Dati (CSV oppure Seriale) ---
    if CSV_FILE_PATH is not None:
        t_raw, ax_raw, ay_raw, az_raw, mic_chunks, run_id = load_from_csv(CSV_FILE_PATH)
    else:
        t_raw, ax_raw, ay_raw, az_raw, mic_chunks, run_id = acquire_serial_data(
            SERIAL_PORT, BAUD_RATE, RECORD_TIME_SEC
        )

    if len(t_raw) < 100:
        raise RuntimeError("Dati insufficienti per procedere con l'analisi.")

    # Pulizia timestamp duplicati e creazione griglia uniforme a 100 Hz
    t_sec_raw = (t_raw - t_raw[0]) / 1000.0
    unique_mask = np.concatenate(([True], np.diff(t_sec_raw) > 0))
    t_sec_raw = t_sec_raw[unique_mask]
    ax_raw, ay_raw, az_raw = ax_raw[unique_mask], ay_raw[unique_mask], az_raw[unique_mask]
    mic_chunks = [mic_chunks[i] for i in range(len(mic_chunks)) if unique_mask[i]]

    t_sec = np.arange(0, t_sec_raw[-1], 1.0 / FS_UNIFORM)

    # --- B. Pipeline Accelerometro (SCG) ---
    ax = np.interp(t_sec, t_sec_raw, ax_raw)
    ay = np.interp(t_sec, t_sec_raw, ay_raw)
    az = np.interp(t_sec, t_sec_raw, az_raw)

    a_mag_raw = np.sqrt(ax**2 + ay**2 + az**2)
    a_mag_centered = a_mag_raw - np.mean(a_mag_raw)

    scg_impulses = apply_bandpass(a_mag_centered, SCG_BAND_LOW, SCG_BAND_HIGH, FS_UNIFORM)
    scg_env = moving_rms(scg_impulses, FS_UNIFORM, SCG_RMS_WIN_SEC)
    scg_filtered = apply_bandpass(scg_env, PCG_LOW_HZ, PCG_HIGH_HZ, FS_UNIFORM)
    scg_filtered -= np.mean(scg_filtered)

    # --- C. Pipeline Microfono (PDM / PCG) ---
    is_raw_audio = any(';' in s for s in mic_chunks[:min(20, len(mic_chunks))])

    if is_raw_audio:
        raw_audio_list = []
        for entry in mic_chunks:
            raw_audio_list.extend([float(x) for x in entry.split(';') if x.strip()])
        raw_audio = np.array(raw_audio_list, dtype=float)

        t_audio = np.linspace(t_sec_raw[0], t_sec_raw[-1], len(raw_audio))
        fs_audio = (len(raw_audio) - 1) / max(t_sec_raw[-1] - t_sec_raw[0], 1e-6)
        print(f"Modalità Audio Grezzo (~{fs_audio:.1f} Hz) -> Sincronizzato a {FS_UNIFORM:.0f} Hz\n")

        audio_centered = raw_audio - np.mean(raw_audio)
        high_cut_audio = min(PCG_AUDIO_HIGH_HZ, 0.45 * fs_audio)
        audio_bandpassed = apply_bandpass(audio_centered, PCG_AUDIO_LOW_HZ, high_cut_audio, fs_audio)
        pcg_env_high_fs = moving_rms(audio_bandpassed, fs_audio, PCG_RMS_WIN_SEC)
        pcg_env_raw = np.interp(t_sec, t_audio, pcg_env_high_fs)
    else:
        print(f"Modalità Inviluppo RMS pre-calcolato -> Sincronizzato a {FS_UNIFORM:.0f} Hz\n")
        mic_vals = np.array([float(x) for x in mic_chunks], dtype=float)
        pcg_env_raw = np.interp(t_sec, t_sec_raw, mic_vals)
        t_audio = t_sec
        fs_audio = FS_UNIFORM
        audio_centered = pcg_env_raw - np.mean(pcg_env_raw)
        audio_bandpassed = pcg_env_raw

    pcg_filtered = apply_bandpass(pcg_env_raw, PCG_LOW_HZ, PCG_HIGH_HZ, FS_UNIFORM)
    pcg_filtered -= np.mean(pcg_filtered)

    # --- D. Analisi Spettrale (Finestre 12s, Passo 1s, Hann, FFT, HPS) ---
    win_samples = int(WINDOW_SEC * FS_UNIFORM)
    step_samples = int(STEP_SEC * FS_UNIFORM)
    hann_win = np.hanning(win_samples)

    fft_freqs = np.fft.rfftfreq(N_FFT, d=1.0 / FS_UNIFORM)
    bpm_axis = fft_freqs * 60.0
    mask = (bpm_axis >= MIN_BPM) & (bpm_axis <= MAX_BPM)
    bpm_valid = bpm_axis[mask]

    window_centers, bpm_estimates = [], []
    scg_spectra_list, pcg_spectra_list, fused_spectra_list = [], [], []

    for start in range(0, len(scg_filtered) - win_samples + 1, step_samples):
        end = start + win_samples

        seg_scg = scg_filtered[start:end] * hann_win
        seg_pcg = pcg_filtered[start:end] * hann_win

        fft_scg_hps = compute_hps(np.abs(np.fft.rfft(seg_scg, n=N_FFT)))
        fft_pcg_hps = compute_hps(np.abs(np.fft.rfft(seg_pcg, n=N_FFT)))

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

    # --- E. Aggregazione Finale (Mediana Robusta e Spettri Medi) ---
    window_centers = np.array(window_centers)
    bpm_estimates = np.array(bpm_estimates)
    median_base = np.median(bpm_estimates)
    std_base = np.std(bpm_estimates)

    scg_norm = np.mean(scg_spectra_list, axis=0)
    pcg_norm = np.mean(pcg_spectra_list, axis=0)
    fft_fused = np.mean(fused_spectra_list, axis=0)

    print("==========================================")
    print(f" FINESTRE ANALIZZATE:            {len(bpm_estimates)}")
    print(f" FREQUENZA CARDIACA (Mediana):   {median_base:.1f} BPM")
    print(f" DEVIAZIONE STANDARD:            ± {std_base:.1f} BPM")
    print("==========================================\n")

    # ==========================================
    # FINESTRA 1: ACCELEROMETRO (SCG)
    # ==========================================
    fig1, axs1 = plt.subplots(3, 1, figsize=(12, 9))
    fig1.suptitle("Elaborazione Accelerometro (SCG)", fontsize=14, fontweight='bold')

    axs1[0].plot(t_sec, a_mag_raw, color='gray', linewidth=0.8, label='Modulo Grezzo (sqrt(ax² + ay² + az²))')
    axs1[0].set_title("1. Segnale Grezzo (include gravità ~1g, respiro e rumore)", fontweight='bold')
    axs1[0].set_ylabel("Acc. [g]")
    axs1[0].grid(True, linestyle='--', alpha=0.5)
    axs1[0].legend(loc="upper right")

    axs1[1].plot(t_sec, scg_filtered, color='crimson', linewidth=1.0,
                 label=f'SCG Filtrato ({PCG_LOW_HZ:.1f} - {PCG_HIGH_HZ:.1f} Hz)')
    axs1[1].set_title("2. Dopo Inviluppo Quadratico/RMS e Filtraggio Passa-Banda", fontweight='bold')
    axs1[1].set_ylabel("Acc. [g]")
    axs1[1].set_xlabel("Tempo [s]")
    axs1[1].grid(True, linestyle='--', alpha=0.5)
    axs1[1].legend(loc="upper right")

    axs1[2].plot(bpm_axis, scg_norm, color='firebrick', linewidth=1.2, label='Spettro FFT Normalizzato + HPS (SCG)')
    axs1[2].set_xlim(30, 200)
    axs1[2].set_title("3. Trasformata di Fourier (FFT) - Accelerometro", fontweight='bold')
    axs1[2].set_ylabel("Ampiezza Norm.")
    axs1[2].set_xlabel("Frequenza Cardiaca [BPM]")
    axs1[2].grid(True, linestyle='--', alpha=0.5)
    axs1[2].legend(loc="upper right")

    fig1.tight_layout()
    safe_savefig(fig1, os.path.join(out_dir, f"plot_1_scg_{run_id}.png"), dpi=150)

    # ==========================================
    # FINESTRA 2: MICROFONO PDM (PCG)
    # ==========================================
    if is_raw_audio:
        fig2, axs2 = plt.subplots(4, 1, figsize=(12, 11))
        fig2.suptitle(f"Elaborazione Microfono PDM (PCG Grezzo @ {fs_audio:.0f} Hz)", fontsize=14, fontweight='bold')

        axs2[0].plot(t_audio, audio_centered, color='gray', linewidth=0.6,
                     label=f'Audio Grezzo Bipolare ({fs_audio:.0f} Hz, senza offset DC)')
        axs2[0].set_title(f"1. Segnale Audio Grezzo Acquisito dal Microfono a {fs_audio:.0f} Hz", fontweight='bold')
        axs2[0].set_ylabel("Ampiezza [ADC]")
        axs2[0].grid(True, linestyle='--', alpha=0.5)
        axs2[0].legend(loc="upper right")

        axs2[1].plot(t_audio, audio_bandpassed, color='royalblue', alpha=0.45, linewidth=0.7,
                     label=f'Toni Cardiaci Filtrati ({PCG_AUDIO_LOW_HZ:.0f} - {PCG_AUDIO_HIGH_HZ:.0f} Hz)')
        axs2[1].plot(t_sec, pcg_env_raw, color='darkorange', linewidth=1.4,
                     label=f'Inviluppo Quadratico RMS ({int(PCG_RMS_WIN_SEC*1000)} ms)')
        axs2[1].set_title("2. Isolamento Toni S1/S2 (20 - 150 Hz) ed Estrazione Inviluppo RMS", fontweight='bold')
        axs2[1].set_ylabel("Ampiezza [ADC]")
        axs2[1].grid(True, linestyle='--', alpha=0.5)
        axs2[1].legend(loc="upper right")

        axs2[2].plot(t_sec, pcg_filtered, color='royalblue', linewidth=1.0,
                     label=f'Inviluppo PCG Filtrato ({PCG_LOW_HZ:.1f} - {PCG_HIGH_HZ:.1f} Hz)')
        axs2[2].set_title("3. Inviluppo Sincronizzato (100 Hz) dopo Passa-Banda Cardiaco", fontweight='bold')
        axs2[2].set_ylabel("Ampiezza")
        axs2[2].set_xlabel("Tempo [s]")
        axs2[2].grid(True, linestyle='--', alpha=0.5)
        axs2[2].legend(loc="upper right")

        axs2[3].plot(bpm_axis, pcg_norm, color='royalblue', linewidth=1.2, label='Spettro FFT Normalizzato + HPS (PCG)')
        axs2[3].set_xlim(30, 200)
        axs2[3].set_title("4. Trasformata di Fourier (FFT) - Microfono", fontweight='bold')
        axs2[3].set_ylabel("Ampiezza Norm.")
        axs2[3].set_xlabel("Frequenza Cardiaca [BPM]")
        axs2[3].grid(True, linestyle='--', alpha=0.5)
        axs2[3].legend(loc="upper right")
    else:
        fig2, axs2 = plt.subplots(3, 1, figsize=(12, 9))
        fig2.suptitle("Elaborazione Microfono PDM (PCG - Inviluppo mic_rms)", fontsize=14, fontweight='bold')

        axs2[0].plot(t_sec, pcg_env_raw, color='gray', linewidth=0.8, label='Inviluppo RMS Grezzo da Arduino (PDM)')
        axs2[0].set_title("1. Segnale Inviluppo RMS Acquisito da Arduino", fontweight='bold')
        axs2[0].set_ylabel("Ampiezza")
        axs2[0].grid(True, linestyle='--', alpha=0.5)
        axs2[0].legend(loc="upper right")

        axs2[1].plot(t_sec, pcg_filtered, color='royalblue', linewidth=1.0,
                     label=f'PCG Filtrato ({PCG_LOW_HZ:.1f} - {PCG_HIGH_HZ:.1f} Hz)')
        axs2[1].set_title("2. Dopo Filtraggio Passa-Banda Cardiaco (rimosso offset DC)", fontweight='bold')
        axs2[1].set_ylabel("Ampiezza")
        axs2[1].set_xlabel("Tempo [s]")
        axs2[1].grid(True, linestyle='--', alpha=0.5)
        axs2[1].legend(loc="upper right")

        axs2[2].plot(bpm_axis, pcg_norm, color='royalblue', linewidth=1.2, label='Spettro FFT Normalizzato + HPS (PCG)')
        axs2[2].set_xlim(30, 200)
        axs2[2].set_title("3. Trasformata di Fourier (FFT) - Microfono", fontweight='bold')
        axs2[2].set_ylabel("Ampiezza Norm.")
        axs2[2].set_xlabel("Frequenza Cardiaca [BPM]")
        axs2[2].grid(True, linestyle='--', alpha=0.5)
        axs2[2].legend(loc="upper right")

    fig2.tight_layout()
    safe_savefig(fig2, os.path.join(out_dir, f"plot_2_pcg_{run_id}.png"), dpi=150)

    # ==========================================
    # FINESTRA 3: SENSOR FUSION SPETTRALE E ANDAMENTO TEMPORALE
    # ==========================================
    fig3, axs3 = plt.subplots(3, 1, figsize=(12, 10))
    fig3.suptitle("Confronto Spettrale e Sensor Fusion (Senza ML)", fontsize=14, fontweight='bold')

    # Pannello 1: Sovrapposizione spettri indipendenti
    axs3[0].plot(bpm_axis, scg_norm, color='firebrick', alpha=0.75, linewidth=1.2, label='Spettro Accelerometro (SCG)')
    axs3[0].plot(bpm_axis, pcg_norm, color='royalblue', alpha=0.75, linewidth=1.2, label='Spettro Microfono (PCG)')
    axs3[0].set_xlim(30, 200)
    axs3[0].set_title("1. Sovrapposizione degli Spettri Indipendenti", fontweight='bold')
    axs3[0].set_ylabel("Ampiezza Norm.")
    axs3[0].grid(True, linestyle='--', alpha=0.5)
    axs3[0].legend(loc="upper right")

    # Pannello 2: Risultato Sensor Fusion spettrale
    axs3[1].plot(bpm_axis, fft_fused, color='black', linewidth=1.8, label='Spettro Fuso (SCG × PCG)')
    axs3[1].axvline(x=median_base, color='green', linestyle='--', linewidth=2,
                    label=f'Battito Mediano Sensor Fusion: {median_base:.1f} BPM')
    axs3[1].set_xlim(30, 200)
    axs3[1].set_title("2. Risultato Sensor Fusion (abbattimento picchi spuri non correlati)", fontweight='bold')
    axs3[1].set_xlabel("Frequenza Cardiaca [BPM]")
    axs3[1].set_ylabel("Ampiezza Fusa")
    axs3[1].grid(True, linestyle='--', alpha=0.5)
    axs3[1].legend(loc="upper right")

    # Pannello 3: Evoluzione temporale su tutte le 49 finestre scorrevoli (passo 1s)
    t_centers = window_centers
    bpm_vals = bpm_estimates

    mean_base = np.mean(bpm_vals)
    std_base_plot = np.std(bpm_vals)
    median_base_plot = np.median(bpm_vals)

    axs3[2].plot(t_centers, bpm_vals, 'o-', color='teal', linewidth=1.2, markersize=4,
                 label=f'Stima singola finestra (tutte le {len(bpm_vals)} finestre - passo 1s)')
    axs3[2].axhline(y=median_base_plot, color='green', linestyle='--', linewidth=2,
                    label=f'Stima Finale Robusta (Mediana = {median_base_plot:.1f} BPM)')
    axs3[2].fill_between(t_centers, mean_base - std_base_plot, mean_base + std_base_plot,
                         color='teal', alpha=0.15,
                         label=f'Banda ±1 Dev. Std. ({mean_base:.1f} ± {std_base_plot:.1f} BPM)')
    axs3[2].set_xlim(0, max(t_sec[-1], t_centers[-1] + 5))
    axs3[2].set_ylim(max(35, np.min(bpm_vals) - 10), min(190, np.max(bpm_vals) + 10))
    axs3[2].set_title(f"3. Evoluzione Temporale della Frequenza Cardiaca sulle {len(bpm_vals)} Finestre Scorrevoli", fontweight='bold')
    axs3[2].set_xlabel("Tempo centrale della finestra [s]")
    axs3[2].set_ylabel("Frequenza Cardiaca [BPM]")
    axs3[2].grid(True, linestyle='--', alpha=0.5)
    axs3[2].legend(loc="upper right")

    fig3.tight_layout()
    fig3.subplots_adjust(top=0.92)
    plot_filename = safe_savefig(fig3, os.path.join(out_dir, f"plot_3_spectral_fusion_{run_id}.png"), dpi=150)

    if SAVE_PLOTS:
        print(f"--> Grafici salvati in '{out_dir}' (es. {os.path.basename(plot_filename)})", flush=True)

    plt.show()
    plt.close('all')