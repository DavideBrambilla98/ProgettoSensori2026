import os
import numpy as np
import matplotlib.pyplot as plt
import config


def safe_savefig(fig, filepath, dpi=150):
    """Salva la figura in PNG se SAVE_PLOTS è attivo."""
    if config.SAVE_PLOTS:
        fig.savefig(filepath, dpi=dpi)
    return filepath


def plot_all(results, run_id, out_dir):
    """Genera e salva i 3 grafici diagnostici (SCG, PCG, Sensor Fusion)."""
    if config.SAVE_PLOTS:
        os.makedirs(out_dir, exist_ok=True)
    t_sec = results["t_sec"]
    bpm_axis = results["bpm_axis"]
    scg_norm = results["scg_norm"]
    pcg_norm = results["pcg_norm"]
    fft_fused = results["fft_fused"]
    median_base = results["median_bpm"]

    # ==========================================
    # FINESTRA 1: ACCELEROMETRO (SCG)
    # ==========================================
    fig1, axs1 = plt.subplots(3, 1, figsize=(12, 9))
    fig1.suptitle("Elaborazione Accelerometro (SCG)", fontsize=14, fontweight='bold')

    axs1[0].plot(t_sec, results["a_mag_raw"], color='gray', linewidth=0.8, label='Modulo Grezzo (sqrt(ax² + ay² + az²))')
    axs1[0].set_title("1. Segnale Grezzo (include gravità ~1g, respiro e rumore)", fontweight='bold')
    axs1[0].set_ylabel("Acc. [g]")
    axs1[0].grid(True, linestyle='--', alpha=0.5)
    axs1[0].legend(loc="upper right")

    axs1[1].plot(t_sec, results["scg_filtered"], color='crimson', linewidth=1.0,
                 label=f'SCG Filtrato ({config.PCG_LOW_HZ:.1f} - {config.PCG_HIGH_HZ:.1f} Hz)')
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
    if results["is_raw_audio"]:
        fs_audio = results["fs_audio"]
        t_audio = results["t_audio"]
        fig2, axs2 = plt.subplots(4, 1, figsize=(12, 11))
        fig2.suptitle(f"Elaborazione Microfono PDM (PCG Grezzo @ {fs_audio:.0f} Hz)", fontsize=14, fontweight='bold')

        axs2[0].plot(t_audio, results["audio_centered"], color='gray', linewidth=0.6,
                     label=f'Audio Grezzo Bipolare ({fs_audio:.0f} Hz, senza offset DC)')
        axs2[0].set_title(f"1. Segnale Audio Grezzo Acquisito dal Microfono a {fs_audio:.0f} Hz", fontweight='bold')
        axs2[0].set_ylabel("Ampiezza [ADC]")
        axs2[0].grid(True, linestyle='--', alpha=0.5)
        axs2[0].legend(loc="upper right")

        axs2[1].plot(t_audio, results["audio_bandpassed"], color='royalblue', alpha=0.45, linewidth=0.7,
                     label=f'Toni Cardiaci Filtrati ({config.PCG_AUDIO_LOW_HZ:.0f} - {config.PCG_AUDIO_HIGH_HZ:.0f} Hz)')
        axs2[1].plot(t_sec, results["pcg_env_raw"], color='darkorange', linewidth=1.4,
                     label=f'Inviluppo Quadratico RMS ({int(config.PCG_RMS_WIN_SEC*1000)} ms)')
        axs2[1].set_title("2. Isolamento Toni S1/S2 (20 - 150 Hz) ed Estrazione Inviluppo RMS", fontweight='bold')
        axs2[1].set_ylabel("Ampiezza [ADC]")
        axs2[1].grid(True, linestyle='--', alpha=0.5)
        axs2[1].legend(loc="upper right")

        axs2[2].plot(t_sec, results["pcg_filtered"], color='royalblue', linewidth=1.0,
                     label=f'Inviluppo PCG Filtrato ({config.PCG_LOW_HZ:.1f} - {config.PCG_HIGH_HZ:.1f} Hz)')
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

        axs2[0].plot(t_sec, results["pcg_env_raw"], color='gray', linewidth=0.8, label='Inviluppo RMS Grezzo da Arduino (PDM)')
        axs2[0].set_title("1. Segnale Inviluppo RMS Acquisito da Arduino", fontweight='bold')
        axs2[0].set_ylabel("Ampiezza")
        axs2[0].grid(True, linestyle='--', alpha=0.5)
        axs2[0].legend(loc="upper right")

        axs2[1].plot(t_sec, results["pcg_filtered"], color='royalblue', linewidth=1.0,
                     label=f'PCG Filtrato ({config.PCG_LOW_HZ:.1f} - {config.PCG_HIGH_HZ:.1f} Hz)')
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

    axs3[0].plot(bpm_axis, scg_norm, color='firebrick', alpha=0.75, linewidth=1.2, label='Spettro Accelerometro (SCG)')
    axs3[0].plot(bpm_axis, pcg_norm, color='royalblue', alpha=0.75, linewidth=1.2, label='Spettro Microfono (PCG)')
    axs3[0].set_xlim(30, 200)
    axs3[0].set_title("1. Sovrapposizione degli Spettri Indipendenti", fontweight='bold')
    axs3[0].set_ylabel("Ampiezza Norm.")
    axs3[0].grid(True, linestyle='--', alpha=0.5)
    axs3[0].legend(loc="upper right")

    axs3[1].plot(bpm_axis, fft_fused, color='black', linewidth=1.8, label='Spettro Fuso (SCG × PCG)')
    axs3[1].axvline(x=median_base, color='green', linestyle='--', linewidth=2,
                    label=f'Battito Mediano Sensor Fusion: {median_base:.1f} BPM')
    axs3[1].set_xlim(30, 200)
    axs3[1].set_title("2. Risultato Sensor Fusion (abbattimento picchi spuri non correlati)", fontweight='bold')
    axs3[1].set_xlabel("Frequenza Cardiaca [BPM]")
    axs3[1].set_ylabel("Ampiezza Fusa")
    axs3[1].grid(True, linestyle='--', alpha=0.5)
    axs3[1].legend(loc="upper right")

    t_centers = results["window_centers"]
    bpm_vals = results["bpm_estimates"]
    mean_base = np.mean(bpm_vals)
    std_base_plot = np.std(bpm_vals)

    axs3[2].plot(t_centers, bpm_vals, 'o-', color='teal', linewidth=1.2, markersize=4,
                 label=f'Stima singola finestra (tutte le {len(bpm_vals)} finestre - passo 1s)')
    axs3[2].axhline(y=median_base, color='green', linestyle='--', linewidth=2,
                    label=f'Stima Finale Robusta (Mediana = {median_base:.1f} BPM)')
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

    if config.SAVE_PLOTS:
        print(f"--> Grafici salvati in '{out_dir}' (es. {os.path.basename(plot_filename)})", flush=True)

    plt.show()
    plt.close('all')