import os
import time
import joblib
import serial
import serial.tools.list_ports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Importa la stessa identica pipeline DSP/feature del training!
from extract_ml_features import (
    extract_features_from_raw,
    load_and_preprocess_signals,
    FS_UNIFORM,
    LOW_CUT_HZ,
    HIGH_CUT_HZ,
    PCG_LOW_HZ,
    PCG_HIGH_HZ,
    PCG_AUDIO_LOW_HZ,
    PCG_AUDIO_HIGH_HZ,
    PCG_RMS_WIN_SEC,
    N_FFT,
    SNR_THRESHOLD
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

# ==========================================
# CONFIGURAZIONE
# ==========================================
# Imposta il nome di un file CSV (es. "raw_data_20261116_210830.csv") per test offline, oppure None per acquisire dalla scheda
INPUT_CSV_FILE = None  # None = acquisizione live da seriale

SERIAL_PORT = None         # None = rilevamento automatico porta USB/Arduino
BAUD_RATE = 115200
RECORD_TIME_SEC = 60
MODEL_FILE = "hr_sensor_fusion_model.joblib"

MIN_BPM, MAX_BPM = 45.0, 180.0
DEFAULT_MAX_BPM_RATE_PER_SEC = 12.0


def safe_savefig(fig, filepath, dpi=150):
    """Salva la figura su percorso assoluto rimuovendo eventuali lock/file vecchi su Windows."""
    abs_path = os.path.abspath(filepath)
    if os.path.exists(abs_path):
        try:
            os.remove(abs_path)
        except OSError:
            base, ext = os.path.splitext(abs_path)
            abs_path = f"{base}_{int(time.time())}{ext}"
    fig.savefig(abs_path, dpi=dpi)
    return abs_path


def apply_physiological_rate_limiter(bpm_series, time_s, max_rate_bpm_s=DEFAULT_MAX_BPM_RATE_PER_SEC):
    """
    Vincolo fisiologico anti-salto: limita la variazione massima istantanea
    tra finestre consecutive per eliminare picchi spuri da urti/artefatti.
    """
    filtered = np.array(bpm_series, dtype=float).copy()
    if len(filtered) < 2:
        return filtered

    init_window = min(3, len(filtered))
    filtered[0] = np.median(filtered[:init_window])

    for i in range(1, len(filtered)):
        dt = max(float(time_s[i] - time_s[i - 1]), 0.5)
        max_delta = max_rate_bpm_s * dt
        delta = filtered[i] - filtered[i - 1]
        if abs(delta) > max_delta:
            filtered[i] = filtered[i - 1] + np.sign(delta) * max_delta

    return filtered


# ==========================================
# ACQUISIZIONE DATI DA SERIALE
# ==========================================
def find_serial_port(preferred=None):
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        raise RuntimeError("Nessuna porta seriale rilevata. Verifica il cavo USB della scheda.")
    if preferred:
        for p in ports:
            if p.device.upper() == preferred.upper():
                return p.device
    for p in ports:
        desc = (p.description or "").lower()
        if any(k in desc for k in ["arduino", "nano", "usb", "ch340", "cp210", "cdc"]):
            print(f"--> Porta rilevata automaticamente: {p.device} ({p.description})")
            return p.device
    print(f"--> Uso prima porta disponibile: {ports[0].device} ({ports[0].description})")
    return ports[0].device


def acquire_serial_data(port, baudrate, duration):
    """Acquisisce sia righe a 5 colonne singole sia chunk audio 'm0;m1;...;m7'."""
    print(f"--> Connessione alla porta {port} ({baudrate} baud)...")
    ser = serial.Serial(port, baudrate, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()

    timestamps, ax_list, ay_list, az_list, mic_str_list = [], [], [], [], []
    print(f"--> Avvio acquisizione ({duration}s). Rimanere immobili sul petto...")
    start_time = time.time()
    last_print = start_time

    while (time.time() - start_time) < duration:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            parts = line.split(',')
            if len(parts) == 5:
                t, ax, ay, az = map(float, parts[:4])
                mic_payload = parts[4].strip()
                _ = [float(x) for x in mic_payload.split(';') if x]

                timestamps.append(t)
                ax_list.append(ax)
                ay_list.append(ay)
                az_list.append(az)
                mic_str_list.append(mic_payload)

            if time.time() - last_print >= 10:
                elapsed = int(time.time() - start_time)
                print(f"    Progresso: {elapsed}/{duration} s - Pacchetti: {len(timestamps)}")
                last_print = time.time()
        except ValueError:
            continue

    ser.close()
    print("--> Acquisizione terminata.\n")
    return (np.array(timestamps), np.array(ax_list),
            np.array(ay_list), np.array(az_list), mic_str_list)


def save_raw(t_raw, ax, ay, az, mic_str_list, run_id):
    fname = os.path.join(BASE_DIR, f"raw_data_{run_id}.csv")
    is_chunk = any(';' in s for s in mic_str_list[:min(10, len(mic_str_list))])
    mic_header = "mic_raw_chunk" if is_chunk else "mic_rms"

    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"timestamp_ms,ax,ay,az,{mic_header}\n")
        for t, x, y, z, m in zip(t_raw, ax, ay, az, mic_str_list):
            f.write(f"{t:.0f},{x:.5f},{y:.5f},{z:.5f},{m}\n")

    print(f"--> Dati grezzi salvati in: {fname}")
    return fname


def check_acquisition(csv_path):
    df = pd.read_csv(csv_path)
    t_raw = df["timestamp_ms"].values
    ax, ay, az = df["ax"].values, df["ay"].values, df["az"].values
    duration_s = (t_raw[-1] - t_raw[0]) / 1000.0
    fs_est = (len(t_raw) - 1) / duration_s
    g_mean = np.mean(np.sqrt(ax**2 + ay**2 + az**2))

    mic_col = df.iloc[:, 4].astype(str).values
    is_chunk = any(';' in s for s in mic_col[:min(10, len(mic_col))])
    total_audio = sum(len([x for x in s.split(';') if x]) for s in mic_col)
    fs_audio = (total_audio - 1) / duration_s

    print("--- CONTROLLI ACQUISIZIONE ---")
    print(f"Pacchetti IMU: {len(t_raw)} ({fs_est:.1f} Hz) | Modulo medio acc.: {g_mean:.3f} g")
    if is_chunk:
        print(f"Modalita' Audio Grezzo Bipolare: {total_audio} campioni ({fs_audio:.1f} Hz)")
    else:
        print(f"Modalita' Inviluppo mic_rms: {total_audio} campioni ({fs_audio:.1f} Hz)")
    if abs(g_mean - 1.0) > 0.2:
        print("ATTENZIONE: modulo medio lontano da 1 g.")
    print()


def compute_diagnostic_signals(csv_path):
    """Ricostruisce segnali temporali e spettri medi FFT per le 3 finestre diagnostiche."""
    sig = load_and_preprocess_signals(csv_path)

    t_sec = sig["t_sec"]
    scg_filtered = sig["scg_filtered"]
    pcg_filtered = sig["pcg_filtered"]

    window = np.hanning(len(t_sec))
    fft_freqs = np.fft.rfftfreq(N_FFT, d=1.0 / FS_UNIFORM)
    bpm_axis = fft_freqs * 60.0
    mask = (bpm_axis >= MIN_BPM) & (bpm_axis <= MAX_BPM)

    fft_scg_plain = np.abs(np.fft.rfft(scg_filtered * window, n=N_FFT))
    fft_pcg_plain = np.abs(np.fft.rfft(pcg_filtered * window, n=N_FFT))

    fft_scg_comp = fft_scg_plain[::2]
    n_hps_scg = len(fft_scg_comp)
    fft_scg_hps = fft_scg_plain.copy()
    fft_scg_hps[:n_hps_scg] = fft_scg_plain[:n_hps_scg] * fft_scg_comp

    fft_pcg_comp = fft_pcg_plain[::2]
    n_hps_pcg = len(fft_pcg_comp)
    fft_pcg_hps = fft_pcg_plain.copy()
    fft_pcg_hps[:n_hps_pcg] = fft_pcg_plain[:n_hps_pcg] * fft_pcg_comp

    scg_norm = np.zeros_like(fft_scg_hps)
    scg_plain_norm = np.zeros_like(fft_scg_plain)
    pcg_norm = np.zeros_like(fft_pcg_hps)
    pcg_plain_norm = np.zeros_like(fft_pcg_plain)

    if np.max(fft_scg_hps[mask]) > 0:
        scg_norm[mask] = fft_scg_hps[mask] / np.max(fft_scg_hps[mask])
    if np.max(fft_scg_plain[mask]) > 0:
        scg_plain_norm[mask] = fft_scg_plain[mask] / np.max(fft_scg_plain[mask])
    if np.max(fft_pcg_hps[mask]) > 0:
        pcg_norm[mask] = fft_pcg_hps[mask] / np.max(fft_pcg_hps[mask])
    if np.max(fft_pcg_plain[mask]) > 0:
        pcg_plain_norm[mask] = fft_pcg_plain[mask] / np.max(fft_pcg_plain[mask])

    snr_scg = np.max(scg_plain_norm[mask]) / (np.mean(scg_plain_norm[mask]) + 1e-6)
    snr_pcg = np.max(pcg_plain_norm[mask]) / (np.mean(pcg_plain_norm[mask]) + 1e-6)

    if snr_scg >= SNR_THRESHOLD and snr_pcg >= SNR_THRESHOLD:
        fft_fused = scg_norm * pcg_norm
    elif snr_pcg > snr_scg:
        fft_fused = 0.8 * pcg_norm + 0.2 * scg_norm
    else:
        fft_fused = 0.8 * scg_norm + 0.2 * pcg_norm

    return (sig, bpm_axis, scg_norm, pcg_norm, fft_fused)


# ==========================================
# MAIN EXECUTION & SENSOR FUSION ML
# ==========================================
if __name__ == "__main__":
    # 0. Caricamento modello ML
    ml_bundle = None
    model_path = os.path.join(BASE_DIR, MODEL_FILE)
    if os.path.exists(model_path):
        ml_bundle = joblib.load(model_path)
        print(f"--> Modello ML caricato: '{ml_bundle['model_name']}' ({len(ml_bundle['feature_cols'])} feature)")
    else:
        print(f"ATTENZIONE: '{MODEL_FILE}' non trovato. Uso solo Baseline Deterministica.")

    # 1. Acquisizione da seriale oppure file CSV offline
    if INPUT_CSV_FILE:
        csv_path = INPUT_CSV_FILE if os.path.isabs(INPUT_CSV_FILE) else os.path.join(BASE_DIR, INPUT_CSV_FILE)
        run_id = os.path.splitext(os.path.basename(csv_path))[0].replace("raw_data_", "")
        print(f"--> Modalita' offline: analisi di '{os.path.basename(csv_path)}'")
    else:
        port = find_serial_port(SERIAL_PORT)
        t_raw, ax, ay, az, mic_str_list = acquire_serial_data(port, BAUD_RATE, RECORD_TIME_SEC)
        if len(t_raw) < 100:
            raise RuntimeError("Errore: Dati insufficienti. Verificare la connessione seriale.")
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = save_raw(t_raw, ax, ay, az, mic_str_list, run_id)

    check_acquisition(csv_path)

    gt_path = csv_path.replace("raw_data_", "gt_")
    gt_df = pd.read_csv(gt_path) if os.path.exists(gt_path) else None

    # 2. Estrazione identica delle feature tramite extract_ml_features.py
    df_feat = extract_features_from_raw(csv_path, gt_df=gt_df)
    df_feat["snr_diff"] = df_feat["snr_scg"] - df_feat["snr_pcg"]
    df_feat["ent_diff"] = df_feat["spec_ent_pcg"] - df_feat["spec_ent_scg"]
    df_feat["bpm_ratio"] = df_feat["bpm_pcg"] / (df_feat["bpm_scg"] + 1e-5)

    # 3. Predizione ML (Hard Switch + Protezione Anti-Armonica Bilaterale + Rate Limiter)
    if ml_bundle is not None:
        X = df_feat[ml_bundle["feature_cols"]].values
        prob_scg = ml_bundle["model"].predict_proba(X)[:, 1]

        bpm_scg = df_feat["bpm_scg"].values
        bpm_pcg = df_feat["bpm_pcg"].values
        ratio = df_feat["bpm_ratio"].values

        agree_mask = df_feat["bpm_diff_sensors"].values < 3.0
        pcg_doubled = (ratio >= 1.90) & (ratio <= 2.10)  # PCG = 2 * SCG
        scg_doubled = (ratio >= 0.47) & (ratio <= 0.53)  # SCG = 2 * PCG

        use_scg = prob_scg >= 0.5
        ml_choice = np.where(use_scg, bpm_scg, bpm_pcg)

        bpm_ml_raw = np.where(
            agree_mask,
            0.5 * (bpm_scg + bpm_pcg),
            np.where(pcg_doubled, bpm_scg,
                     np.where(scg_doubled, bpm_pcg, ml_choice))
        )
        max_rate = ml_bundle.get("max_bpm_rate_per_sec", DEFAULT_MAX_BPM_RATE_PER_SEC)
        bpm_ml = apply_physiological_rate_limiter(bpm_ml_raw, df_feat["time_s"].values, max_rate)
    else:
        prob_scg = np.full(len(df_feat), 0.5)
        bpm_ml = df_feat["bpm_baseline_fusion"].values

    df_feat["prob_scg"] = np.round(prob_scg, 3)
    df_feat["bpm_ml_estimated"] = np.round(bpm_ml, 2)

    median_ml = np.median(bpm_ml)
    mean_ml = np.mean(bpm_ml)
    median_base = np.median(df_feat["bpm_baseline_fusion"])

    print(f"--- RISULTATI SENSOR FUSION ML ({len(df_feat)} finestre) ---")
    print("==========================================================")
    print(f" ML HARD SWITCH -> Mediana: {median_ml:.1f} BPM | Media: {mean_ml:.1f} BPM")
    print(f" BASELINE       -> Mediana: {median_base:.1f} BPM")
    if gt_df is not None:
        mae_ml = np.mean(np.abs(df_feat["bpm_ml_estimated"] - df_feat["bpm_ground_truth"]))
        mae_base = np.mean(np.abs(df_feat["bpm_baseline_fusion"] - df_feat["bpm_ground_truth"]))
        print(f" MAE vs GT      -> ML: {mae_ml:.2f} BPM | Baseline: {mae_base:.2f} BPM")
    print("==========================================================\n", flush=True)

    # 4. Salvataggio risultati in sottocartella dedicata (CSV + 4 PNG)
    out_dir = os.path.join(BASE_DIR, "risultati_output")
    os.makedirs(out_dir, exist_ok=True)
    res_filename = os.path.join(out_dir, f"fusion_bpm_{run_id}.csv")
    df_feat[["time_s", "bpm_scg", "bpm_pcg", "bpm_baseline_fusion", "bpm_ml_estimated", "prob_scg"]].to_csv(
        res_filename, index=False
    )
    print(f"--> Tabella risultati salvata in: {res_filename}", flush=True)

    # Calcolo segnali e spettri medi per le finestre diagnostiche 1, 2 e 3
    sig, bpm_axis, scg_norm, pcg_norm, fft_fused = compute_diagnostic_signals(csv_path)
    t_sec = sig["t_sec"]
    a_mag_raw = sig["a_mag_raw"]
    scg_filtered = sig["scg_filtered"]
    pcg_env_raw = sig["pcg_env_raw"]
    pcg_filtered = sig["pcg_filtered"]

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

    axs1[1].plot(t_sec, scg_filtered, color='crimson', linewidth=1.0, label=f'SCG Filtrato ({PCG_LOW_HZ:.1f} - {PCG_HIGH_HZ:.1f} Hz)')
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
    if sig["is_raw_audio"]:
        fig2, axs2 = plt.subplots(4, 1, figsize=(12, 11))
        fs_aud = sig["fs_audio"]
        fig2.suptitle(f"Elaborazione Microfono PDM (PCG Grezzo @ {fs_aud:.0f} Hz)", fontsize=14, fontweight='bold')

        axs2[0].plot(sig["t_audio"], sig["audio_centered"], color='gray', linewidth=0.6,
                     label=f'Audio Grezzo Bipolare ({fs_aud:.0f} Hz, senza offset DC)')
        axs2[0].set_title(f"1. Segnale Audio Grezzo Acquisito dal Microfono a {fs_aud:.0f} Hz", fontweight='bold')
        axs2[0].set_ylabel("Ampiezza [ADC]")
        axs2[0].grid(True, linestyle='--', alpha=0.5)
        axs2[0].legend(loc="upper right")

        axs2[1].plot(sig["t_audio"], sig["audio_bandpassed"], color='royalblue', alpha=0.45, linewidth=0.7,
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
    # FINESTRA 3: SENSOR FUSION SPETTRALE E ANDAMENTO TEMPORALE (SOLO SENSOR FUSION)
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

    # Pannello 3: Evoluzione temporale sulle finestre scorrevoli (un punto ogni 5s)
    step_plot = 5  # 1 punto ogni 5 secondi (con STEP_SEC = 1.0)
    t_centers = df_feat["time_s"].values[::step_plot]
    bpm_vals = df_feat["bpm_baseline_fusion"].values[::step_plot]

    mean_base = np.mean(bpm_vals)
    std_base = np.std(bpm_vals)
    median_base_plot = np.median(bpm_vals)

    axs3[2].plot(t_centers, bpm_vals, 'o-', color='teal', linewidth=1.5, markersize=6,
                 label='Stima singola finestra (ogni 5s - Solo Sensor Fusion)')
    axs3[2].axhline(y=median_base_plot, color='green', linestyle='--', linewidth=2,
                    label=f'Stima Finale Robusta (Mediana = {median_base_plot:.1f} BPM)')
    axs3[2].fill_between(t_centers, mean_base - std_base, mean_base + std_base,
                         color='teal', alpha=0.15,
                         label=f'Banda ±1 Dev. Std. ({mean_base:.1f} ± {std_base:.1f} BPM)')
    axs3[2].set_xlim(0, max(t_sec[-1], t_centers[-1] + 5))
    axs3[2].set_ylim(max(35, np.min(bpm_vals) - 10), min(190, np.max(bpm_vals) + 10))
    axs3[2].set_title("3. Evoluzione Temporale della Frequenza Cardiaca sulle Finestre Scorrevoli", fontweight='bold')
    axs3[2].set_xlabel("Tempo centrale della finestra [s]")
    axs3[2].set_ylabel("Frequenza Cardiaca [BPM]")
    axs3[2].grid(True, linestyle='--', alpha=0.5)
    axs3[2].legend(loc="upper right")

    fig3.tight_layout()
    fig3.subplots_adjust(top=0.92)
    safe_savefig(fig3, os.path.join(out_dir, f"plot_3_spectral_fusion_{run_id}.png"), dpi=150)

    # ==========================================
    # FINESTRA 4: EVOLUZIONE TEMPORALE E DECISIONE ML
    # ==========================================
    fig4, axs4 = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig4.suptitle(f"Analisi Temporale Sensor Fusion ML ({run_id})", fontsize=14, fontweight='bold')

    if gt_df is not None:
        axs4[0].plot(df_feat["time_s"], df_feat["bpm_ground_truth"], 'k--', linewidth=2, label='Ground Truth')
    axs4[0].plot(df_feat["time_s"], df_feat["bpm_scg"], color='crimson', alpha=0.45, linestyle='--', label='Solo SCG (IMU)')
    axs4[0].plot(df_feat["time_s"], df_feat["bpm_pcg"], color='royalblue', alpha=0.45, linestyle='--', label='Solo PCG (Mic)')
    axs4[0].plot(df_feat["time_s"], df_feat["bpm_baseline_fusion"], color='orange', alpha=0.85, linewidth=1.3, label='Baseline Deterministica')
    axs4[0].plot(df_feat["time_s"], df_feat["bpm_ml_estimated"], marker='o', markersize=4, color='darkgreen', linewidth=2.0, label='ML Hard Switch (Finale)')
    axs4[0].axhline(y=median_ml, color='black', linestyle=':', linewidth=1.4, label=f'Mediana ML: {median_ml:.1f} BPM')
    axs4[0].set_ylim(MIN_BPM, MAX_BPM)
    axs4[0].set_title("1. Frequenza Cardiaca Stimata nel Tempo", fontweight='bold')
    axs4[0].set_ylabel("Frequenza [BPM]")
    axs4[0].legend(loc="upper right")
    axs4[0].grid(True, linestyle='--', alpha=0.5)

    axs4[1].plot(df_feat["time_s"], df_feat["prob_scg"], color='purple', linewidth=1.8, label='Probabilità Affidabilità SCG (IMU)')
    axs4[1].axhline(y=0.5, color='gray', linestyle='--', linewidth=1.2, label='Soglia Switch (0.5: sopra=SCG, sotto=PCG)')
    axs4[1].set_ylim(-0.05, 1.05)
    axs4[1].set_title("2. Decisione del Classificatore ML nel Tempo", fontweight='bold')
    axs4[1].set_ylabel("Probabilità SCG")
    axs4[1].legend(loc="upper right")
    axs4[1].grid(True, linestyle='--', alpha=0.5)

    axs4[2].plot(df_feat["time_s"], df_feat["bpm_ratio"], color='teal', linewidth=1.6, label='bpm_ratio (PCG / SCG)')
    axs4[2].axhline(y=1.0, color='gray', linestyle='--', linewidth=1.0, label='Accordo Sensori (1.0)')
    axs4[2].axhline(y=2.0, color='red', linestyle=':', linewidth=1.2, label='Raddoppio Armonico PCG (2.0)')
    axs4[2].set_title("3. Rapporto Armonico tra Sensori (Feature Principale)", fontweight='bold')
    axs4[2].set_xlabel("Tempo [s]")
    axs4[2].set_ylabel("Rapporto BPM")
    axs4[2].legend(loc="upper right")
    axs4[2].grid(True, linestyle='--', alpha=0.5)

    fig4.tight_layout()
    plot_filename = safe_savefig(fig4, os.path.join(out_dir, f"plot_4_ml_timeline_{run_id}.png"), dpi=150)
    print(f"--> Tutte le 4 finestre grafiche salvate in '{out_dir}' (es. {os.path.basename(plot_filename)})", flush=True)

    plt.show()
    plt.close('all')