import serial
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ==========================================
# CONFIGURAZIONE
# ==========================================
SERIAL_PORT = 'COM4'       # Imposta la porta COM corretta
BAUD_RATE = 115200         # Baud rate configurato su Arduino
RECORD_TIME_SEC = 60       # Durata totale acquisizione (60 secondi)

# Parametri analisi a finestre scorrevoli (Sliding Window FFT)
WINDOW_SEC = 15.0          # Durata singola finestra di analisi (15 s)
STEP_SEC = 5.0             # Passo di scorrimento tra finestre (5 s -> 10 s di sovrapposizione)
ZERO_PAD_SEC = 60.0        # Lunghezza equivalente con zero-padding (risoluzione 1 BPM)

# Range di frequenza cardiaca fisiologica (in BPM e Hz)
MIN_BPM, MAX_BPM = 45.0, 180.0
LOW_CUT_HZ = MIN_BPM / 60.0   # 0.75 Hz
HIGH_CUT_HZ = MAX_BPM / 60.0  # 3.00 Hz

# Banda acustica dei toni cardiaci S1 e S2 (Hz) e finestra RMS (s)
PCG_BAND_LOW = 20.0
PCG_BAND_HIGH = 150.0
RMS_WINDOW_SEC = 0.020        # Finestra mobile di 20 ms

# ==========================================
# FUNZIONI DI ELABORAZIONE
# ==========================================
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data)

def moving_rms(signal, fs, window_sec):
    win_samples = max(1, int(round(window_sec * fs)))
    kernel = np.ones(win_samples) / win_samples
    mean_sq = np.convolve(signal ** 2, kernel, mode='same')
    return np.sqrt(np.maximum(0.0, mean_sq))

# ==========================================
# ACQUISIZIONE DATI DA SERIALE
# ==========================================
def acquire_serial_data(port, baudrate, duration):
    print(f"--> Connessione alla porta {port} ({baudrate} baud)...")
    ser = serial.Serial(port, baudrate, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()

    timestamps, ax_list, ay_list, az_list = [], [], [], []
    raw_audio_list = []

    print(f"--> Avvio acquisizione ({duration}s). Rimanere immobili sul petto...")
    start_time = time.time()
    last_print = start_time

    while (time.time() - start_time) < duration:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            parts = line.split(',')

            if len(parts) == 5:
                t, ax, ay, az = map(float, parts[:4])
                audio_chunk = [float(x) for x in parts[4].split(';') if x]

                timestamps.append(t)
                ax_list.append(ax)
                ay_list.append(ay)
                az_list.append(az)
                raw_audio_list.extend(audio_chunk)

            if time.time() - last_print >= 10:
                elapsed = int(time.time() - start_time)
                print(f"    Progresso: {elapsed}/{duration} s - Campioni Acc: {len(timestamps)} | Audio: {len(raw_audio_list)}")
                last_print = time.time()

        except ValueError:
            continue

    ser.close()
    print("--> Acquisizione terminata.\n")
    return (np.array(timestamps), np.array(ax_list),
            np.array(ay_list), np.array(az_list),
            np.array(raw_audio_list))

# ==========================================
# MAIN EXECUTION & ELABORAZIONE
# ==========================================
if __name__ == "__main__":
    # 1. Acquisizione Dati Grezzi
    t_raw, ax, ay, az, raw_audio = acquire_serial_data(SERIAL_PORT, BAUD_RATE, RECORD_TIME_SEC)

    if len(t_raw) < 100 or len(raw_audio) < 500:
        raise RuntimeError("Errore: Dati insufficienti. Verificare la connessione seriale.")

    # 2. Assi Temporali e Frequenze di Campionamento Reali
    t_sec = (t_raw - t_raw[0]) / 1000.0
    fs_acc = 1.0 / np.mean(np.diff(t_sec))

    t_audio = np.linspace(t_sec[0], t_sec[-1], len(raw_audio))
    fs_audio = (len(raw_audio) - 1) / (t_sec[-1] - t_sec[0])

    print(f"Frequenza campionamento Accelerometro (fs_acc): {fs_acc:.2f} Hz")
    print(f"Frequenza campionamento Microfono (fs_audio):   {fs_audio:.2f} Hz\n")

    # 3. Pipeline Accelerometro (SCG @ ~100 Hz)
    a_mag_raw = np.sqrt(ax**2 + ay**2 + az**2)          # Modulo triassiale (include 1g + respiro)
    a_mag_centered = a_mag_raw - np.mean(a_mag_raw)     # Rimozione componente continua (DC)
    scg_filtered = apply_bandpass(a_mag_centered, lowcut=LOW_CUT_HZ, highcut=HIGH_CUT_HZ, fs=fs_acc, order=4)

    # 4. Pipeline Microfono (PCG @ ~500 Hz -> Sincronizzato @ ~100 Hz)
    # Step 4a: Rimozione DC e filtro acustico passa-banda (20 - 150 Hz) per isolare S1 e S2
    audio_centered = raw_audio - np.mean(raw_audio)
    audio_bandpassed = apply_bandpass(audio_centered, lowcut=PCG_BAND_LOW, highcut=PCG_BAND_HIGH, fs=fs_audio, order=4)

    # Step 4b: Estrazione inviluppo RMS mobile (finestra 20 ms)
    pcg_rms_env = moving_rms(audio_bandpassed, fs=fs_audio, window_sec=RMS_WINDOW_SEC)

    # Step 4c: Ricampionamento sull'asse temporale dell'accelerometro (sincronizzazione)
    pcg_rms_sync = np.interp(t_sec, t_audio, pcg_rms_env)

    # Step 4d: Rimozione valore medio e filtro passa-banda cardiaco (0.75 - 3.0 Hz)
    pcg_rms_centered = pcg_rms_sync - np.mean(pcg_rms_sync)
    pcg_filtered = apply_bandpass(pcg_rms_centered, lowcut=LOW_CUT_HZ, highcut=HIGH_CUT_HZ, fs=fs_acc, order=4)

    # 5. ANALISI SPETTRALE SU FINESTRE SCORREVOLI DA 15s + ZERO-PADDING
    win_len = min(len(scg_filtered), int(round(WINDOW_SEC * fs_acc)))
    step_len = max(1, int(round(STEP_SEC * fs_acc)))
    n_fft = max(win_len, int(round(ZERO_PAD_SEC * fs_acc)))

    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs_acc)
    bpm_axis = fft_freqs * 60.0  # Conversione Hz -> BPM
    mask = (bpm_axis >= MIN_BPM) & (bpm_axis <= MAX_BPM)
    bpm_valid = bpm_axis[mask]

    window_centers = []
    bpm_estimates = []
    scg_spectra_list = []
    pcg_spectra_list = []
    fused_spectra_list = []

    print(f"--- Stime sulle sotto-finestre da {WINDOW_SEC:.0f} s (passo {STEP_SEC:.0f} s) ---")
    for idx_w, start_idx in enumerate(range(0, len(scg_filtered) - win_len + 1, step_len), start=1):
        end_idx = start_idx + win_len
        seg_scg = scg_filtered[start_idx:end_idx]
        seg_pcg = pcg_filtered[start_idx:end_idx]

        # Applicazione finestra di Hann e FFT con zero-padding
        hann = np.hanning(win_len)
        fft_scg = np.abs(np.fft.rfft(seg_scg * hann, n=n_fft))
        fft_pcg = np.abs(np.fft.rfft(seg_pcg * hann, n=n_fft))

        # Normalizzazione in banda fisiologica (45 - 180 BPM)
        scg_norm = np.zeros_like(fft_scg)
        pcg_norm = np.zeros_like(fft_pcg)

        if np.max(fft_scg[mask]) > 0:
            scg_norm[mask] = fft_scg[mask] / np.max(fft_scg[mask])
        if np.max(fft_pcg[mask]) > 0:
            pcg_norm[mask] = fft_pcg[mask] / np.max(fft_pcg[mask])

        # Sensor Fusion sulla singola finestra
        fft_fused = scg_norm * pcg_norm
        peak_idx = np.argmax(fft_fused[mask])
        est_bpm = bpm_valid[peak_idx]

        t_start_w = t_sec[start_idx]
        t_end_w = t_sec[end_idx - 1]
        window_centers.append(0.5 * (t_start_w + t_end_w))
        bpm_estimates.append(est_bpm)
        scg_spectra_list.append(scg_norm)
        pcg_spectra_list.append(pcg_norm)
        fused_spectra_list.append(fft_fused)

        print(f"  Finestra {idx_w:2d} [{t_start_w:4.1f}s - {t_end_w:4.1f}s]: {est_bpm:5.1f} BPM")

    # 6. AGGREGAZIONE FINALE (Mediana robusta e statistica)
    window_centers = np.array(window_centers)
    bpm_estimates = np.array(bpm_estimates)

    estimated_bpm = np.median(bpm_estimates)
    mean_bpm = np.mean(bpm_estimates)
    std_bpm = np.std(bpm_estimates)

    # Spettri mediati su tutte le sotto-finestre (metodo tipo Welch)
    mean_scg_norm = np.mean(scg_spectra_list, axis=0)
    mean_pcg_norm = np.mean(pcg_spectra_list, axis=0)
    mean_fft_fused = np.mean(fused_spectra_list, axis=0)

    print("\n==========================================")
    print(f" FREQUENZA CARDIACA FINALE (Mediana): {estimated_bpm:.1f} BPM")
    print(f" Media ± Dev. Std. sulle finestre:    {mean_bpm:.1f} ± {std_bpm:.1f} BPM")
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

    axs1[1].plot(t_sec, scg_filtered, color='crimson', linewidth=1.0, label=f'SCG Filtrato ({LOW_CUT_HZ:.2f} - {HIGH_CUT_HZ:.1f} Hz)')
    axs1[1].set_title("2. Dopo Filtraggio Passa-Banda (rimossi offset DC, respiro e vibrazioni alte)", fontweight='bold')
    axs1[1].set_ylabel("Acc. [g]")
    axs1[1].set_xlabel("Tempo [s]")
    axs1[1].grid(True, linestyle='--', alpha=0.5)
    axs1[1].legend(loc="upper right")

    axs1[2].plot(bpm_axis, mean_scg_norm, color='firebrick', linewidth=1.2, label=f'Spettro FFT Medio su finestre da {WINDOW_SEC:.0f}s (SCG)')
    axs1[2].set_xlim(30, 200)
    axs1[2].set_title("3. Trasformata di Fourier (FFT) - Accelerometro", fontweight='bold')
    axs1[2].set_ylabel("Ampiezza Norm.")
    axs1[2].set_xlabel("Frequenza Cardiaca [BPM]")
    axs1[2].grid(True, linestyle='--', alpha=0.5)
    axs1[2].legend(loc="upper right")

    plt.tight_layout()

    # ==========================================
    # FINESTRA 2: MICROFONO PDM (PCG)
    # ==========================================
    fig2, axs2 = plt.subplots(4, 1, figsize=(12, 11))
    fig2.suptitle(f"Elaborazione Microfono PDM (PCG @ {fs_audio:.0f} Hz)", fontsize=14, fontweight='bold')

    axs2[0].plot(t_audio, audio_centered, color='gray', linewidth=0.6, label=f'Audio Grezzo ({fs_audio:.0f} Hz, senza offset DC)')
    axs2[0].set_title(f"1. Segnale Audio Grezzo Acquisito a {fs_audio:.0f} Hz", fontweight='bold')
    axs2[0].set_ylabel("Ampiezza [ADC]")
    axs2[0].grid(True, linestyle='--', alpha=0.5)
    axs2[0].legend(loc="upper right")

    axs2[1].plot(t_audio, audio_bandpassed, color='royalblue', alpha=0.5, linewidth=0.7,
                 label=f'Toni Cardiaci Filtrati ({PCG_BAND_LOW:.0f} - {PCG_BAND_HIGH:.0f} Hz)')
    axs2[1].plot(t_audio, pcg_rms_env, color='darkorange', linewidth=1.5,
                 label=f'Inviluppo RMS Mobile ({int(RMS_WINDOW_SEC*1000)} ms)')
    axs2[1].set_title("2. Isolamento Toni S1/S2 (20 - 150 Hz) ed Estrazione Inviluppo RMS", fontweight='bold')
    axs2[1].set_ylabel("Ampiezza [ADC]")
    axs2[1].grid(True, linestyle='--', alpha=0.5)
    axs2[1].legend(loc="upper right")

    axs2[2].plot(t_sec, pcg_filtered, color='royalblue', linewidth=1.0,
                 label=f'PCG Filtrato ({LOW_CUT_HZ:.2f} - {HIGH_CUT_HZ:.1f} Hz)')
    axs2[2].set_title(f"3. Inviluppo RMS Sincronizzato ({fs_acc:.0f} Hz) dopo Filtraggio Passa-Banda Cardiaco", fontweight='bold')
    axs2[2].set_ylabel("Ampiezza")
    axs2[2].set_xlabel("Tempo [s]")
    axs2[2].grid(True, linestyle='--', alpha=0.5)
    axs2[2].legend(loc="upper right")

    axs2[3].plot(bpm_axis, mean_pcg_norm, color='royalblue', linewidth=1.2, label=f'Spettro FFT Medio su finestre da {WINDOW_SEC:.0f}s (PCG)')
    axs2[3].set_xlim(30, 200)
    axs2[3].set_title("4. Trasformata di Fourier (FFT) - Microfono", fontweight='bold')
    axs2[3].set_ylabel("Ampiezza Norm.")
    axs2[3].set_xlabel("Frequenza Cardiaca [BPM]")
    axs2[3].grid(True, linestyle='--', alpha=0.5)
    axs2[3].legend(loc="upper right")

    plt.tight_layout()

    # ==========================================
    # FINESTRA 3: SENSOR FUSION E TREND TEMPORALE
    # ==========================================
    fig3, axs3 = plt.subplots(3, 1, figsize=(12, 10))
    fig3.suptitle("Sensor Fusion Spettrale e Andamento Temporale BPM", fontsize=14, fontweight='bold')

    # Pannello 1: Sovrapposizione spettri medi
    axs3[0].plot(bpm_axis, mean_scg_norm, color='firebrick', alpha=0.75, linewidth=1.2, label='Spettro Medio Accelerometro (SCG)')
    axs3[0].plot(bpm_axis, mean_pcg_norm, color='royalblue', alpha=0.75, linewidth=1.2, label='Spettro Medio Microfono (PCG)')
    axs3[0].set_xlim(30, 200)
    axs3[0].set_title("1. Sovrapposizione degli Spettri Medi Indipendenti", fontweight='bold')
    axs3[0].set_ylabel("Ampiezza Norm.")
    axs3[0].grid(True, linestyle='--', alpha=0.5)
    axs3[0].legend(loc="upper right")

    # Pannello 2: Spettro fuso medio
    axs3[1].plot(bpm_axis, mean_fft_fused, color='black', linewidth=1.8, label='Spettro Fuso Medio (SCG × PCG)')
    axs3[1].axvline(x=estimated_bpm, color='green', linestyle='--', linewidth=2,
                    label=f'Mediana Finale: {estimated_bpm:.1f} BPM')
    axs3[1].set_xlim(30, 200)
    axs3[1].set_title("2. Risultato Sensor Fusion (abbattimento picchi spuri non correlati)", fontweight='bold')
    axs3[1].set_xlabel("Frequenza Cardiaca [BPM]")
    axs3[1].set_ylabel("Ampiezza Fusa")
    axs3[1].grid(True, linestyle='--', alpha=0.5)
    axs3[1].legend(loc="upper right")

    # Pannello 3: Evoluzione delle stime nelle finestre da 15 s
    axs3[2].plot(window_centers, bpm_estimates, 'o-', color='teal', linewidth=1.5, markersize=6,
                 label=f'Stima singola finestra ({WINDOW_SEC:.0f}s)')
    axs3[2].axhline(y=estimated_bpm, color='green', linestyle='--', linewidth=2,
                    label=f'Stima Finale Robusta (Mediana = {estimated_bpm:.1f} BPM)')
    axs3[2].fill_between(window_centers, mean_bpm - std_bpm, mean_bpm + std_bpm,
                         color='teal', alpha=0.12, label=f'Banda ±1 Dev. Std. ({mean_bpm:.1f} ± {std_bpm:.1f} BPM)')
    axs3[2].set_xlim(0, RECORD_TIME_SEC)
    axs3[2].set_ylim(max(35, np.min(bpm_estimates) - 10), min(190, np.max(bpm_estimates) + 10))
    axs3[2].set_title("3. Evoluzione Temporale della Frequenza Cardiaca sulle Finestre Scorrevoli", fontweight='bold')
    axs3[2].set_xlabel("Tempo centrale della finestra [s]")
    axs3[2].set_ylabel("Frequenza Cardiaca [BPM]")
    axs3[2].grid(True, linestyle='--', alpha=0.5)
    axs3[2].legend(loc="upper right")

    plt.tight_layout()
    plt.show()