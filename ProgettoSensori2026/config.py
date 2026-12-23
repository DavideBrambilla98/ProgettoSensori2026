import os

# ==========================================
# PERCORSI E SORGENTE DATI
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots_output")  # Cartella dedicata ai grafici

# Se CSV_FILE_PATH è impostato, legge dal file CSV.
# Se è None, avvia l'acquisizione in tempo reale dalla seriale di Arduino.
CSV_FILE_PATH = os.path.join(BASE_DIR, "raw_data_20261201_185826.csv")

SERIAL_PORT = 'COM4'                     # Porta COM di Arduino
BAUD_RATE = 115200                       # Baud rate seriale
RECORD_TIME_SEC = 60                     # Durata acquisizione da Arduino (60 s)
SAVE_RAW_CSV = True                      # Salva i dati se acquisiti da seriale
SAVE_PLOTS = True                        # Salva i grafici PNG nella cartella dello script

# ==========================================
# PARAMETRI DSP E ANALISI SPETTRALE
# ==========================================
FS_UNIFORM = 100.0                       # Frequenza comune di sincronizzazione (100 Hz)
WINDOW_SEC = 12.0                        # Finestra di Hann (12 s)
STEP_SEC = 1.0                           # Passo di scorrimento (1 s -> 49 finestre su 60s)
N_FFT = 8192                             # Punti FFT con zero-padding (risoluzione ~0.73 BPM)

# Bande di filtraggio (Hz) e finestre inviluppo
MIN_BPM, MAX_BPM = 45.0, 180.0
SCG_BAND_LOW, SCG_BAND_HIGH = 5.0, 25.0            # Impulsi meccanici SCG
PCG_AUDIO_LOW_HZ, PCG_AUDIO_HIGH_HZ = 20.0, 150.0  # Toni acustici S1/S2
PCG_LOW_HZ, PCG_HIGH_HZ = 0.5, 6.0                 # Banda larga post-inviluppo (preserva 2f per HPS)

SCG_RMS_WIN_SEC = 0.080                  # Inviluppo RMS accelerometro: 80 ms
PCG_RMS_WIN_SEC = 0.020                  # Inviluppo RMS microfono: 20 ms