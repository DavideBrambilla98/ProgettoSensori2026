import os
import config
from acquisition import load_from_csv, acquire_serial_data
from elaboration import process_signals
from plot import plot_all


def main():
    out_dir = config.BASE_DIR

    # 1. Acquisizione (CSV oppure Seriale)
    if config.CSV_FILE_PATH is not None:
        t_raw, ax_raw, ay_raw, az_raw, mic_chunks, run_id = load_from_csv(config.CSV_FILE_PATH)
    else:
        t_raw, ax_raw, ay_raw, az_raw, mic_chunks, run_id = acquire_serial_data(
            config.SERIAL_PORT,
            config.BAUD_RATE,
            config.RECORD_TIME_SEC,
            save_csv=config.SAVE_RAW_CSV,
            out_dir=out_dir,
        )

    # 2. Elaborazione DSP e Sensor Fusion
    results = process_signals(t_raw, ax_raw, ay_raw, az_raw, mic_chunks)

    print("==========================================")
    print(f" FINESTRE ANALIZZATE:            {len(results['bpm_estimates'])}")
    print(f" FREQUENZA CARDIACA (Mediana):   {results['median_bpm']:.1f} BPM")
    print(f" DEVIAZIONE STANDARD:            ± {results['std_bpm']:.1f} BPM")
    print("==========================================\n")

    # 3. Plot e salvataggio PNG
    plot_all(results, run_id, config.PLOTS_DIR)


if __name__ == "__main__":
    main()