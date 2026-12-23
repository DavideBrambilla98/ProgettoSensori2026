import csv
import os
import time
from datetime import datetime
import numpy as np
import serial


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
    return (
        np.array(t_raw),
        np.array(ax_raw),
        np.array(ay_raw),
        np.array(az_raw),
        mic_chunks,
        run_id,
    )


def acquire_serial_data(port, baudrate, duration, save_csv=True, out_dir="."):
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
    if save_csv and len(timestamps) > 0:
        filename = os.path.join(out_dir, f"{run_id}.csv")
        with open(filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_ms", "ax", "ay", "az", "mic_rms"])
            for row in zip(timestamps, ax_list, ay_list, az_list, raw_audio_chunks):
                writer.writerow(row)
        print(f"--> Dati grezzi salvati in '{filename}'.\n")

    return (
        np.array(timestamps),
        np.array(ax_list),
        np.array(ay_list),
        np.array(az_list),
        raw_audio_chunks,
        run_id,
    )