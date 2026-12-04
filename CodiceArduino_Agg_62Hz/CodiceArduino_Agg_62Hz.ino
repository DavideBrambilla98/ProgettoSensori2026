#include <Arduino_LSM9DS1.h>
#include <PDM.h>
#include <Wire.h>

// ==========================================
// PARAMETRI DI ACQUISIZIONE E DECIMAZIONE
// ==========================================
const int PDM_SAMPLE_RATE    = 16000; // Frequenza nativa microfono (16 kHz)
const int PDM_GAIN           = 30;    // Guadagno digitale aumentato (default: 20)
const int DECIMATION_FACTOR  = 32;    // Media ogni 32 campioni -> 16000 / 32 = 500 Hz
const int PDM_BUFFER_SAMPLES = 256;   // 256 campioni a 16 kHz = 16 ms esatti
const int MAX_AUDIO_CHUNK    = PDM_BUFFER_SAMPLES / DECIMATION_FACTOR; // 8 campioni

// Registri interni IMU LSM9DS1 per impostare fondo scala +-2g a 119 Hz
const uint8_t LSM9DS1_ACC_ADDR  = 0x6B;
const uint8_t CTRL_REG6_XL      = 0x20;
const uint8_t ODR_119HZ_FS_2G   = 0x60; // ODR(Output Data Rate) = 119 Hz (011), FS = +-2g (00)

// Buffer per callback PDM
short pdmBuffer[PDM_BUFFER_SAMPLES];
volatile int16_t decimatedChunk[MAX_AUDIO_CHUNK];
volatile int chunkCount = 0;
volatile bool newAudioReady = false;

// ==========================================
// CALLBACK INTERRUPT MICROFONO (ogni 16 ms)
// ==========================================
void onPDMdata() {
  int bytesAvailable = PDM.available();
  if (bytesAvailable <= 0) return;

  if (bytesAvailable > (int)sizeof(pdmBuffer)) {
    bytesAvailable = sizeof(pdmBuffer);
  }

  PDM.read(pdmBuffer, bytesAvailable);
  int samplesRead = bytesAvailable / 2; // 2 byte per campione (16-bit)
  int blocks = samplesRead / DECIMATION_FACTOR;
  if (blocks > MAX_AUDIO_CHUNK) {
    blocks = MAX_AUDIO_CHUNK;
  }

  // Media a blocchi non sovrapposti di 32 campioni (16 kHz -> 500 Hz)
  for (int i = 0; i < blocks; i++) {
    long sum = 0;
    int offset = i * DECIMATION_FACTOR;
    for (int j = 0; j < DECIMATION_FACTOR; j++) {
      sum += pdmBuffer[offset + j];
    }
    decimatedChunk[i] = (int16_t)(sum / DECIMATION_FACTOR);
  }

  chunkCount = blocks;
  newAudioReady = true;
}

// ==========================================
// SETUP
// ==========================================
void setup() {
  Serial.begin(115200);
  while (!Serial);

  // 1. Inizializzazione IMU (Accelerometro)
  if (!IMU.begin()) {
    Serial.println("Errore inizializzazione IMU!");
    while (1);
  }

  // Impostazione fondo scala accelerometro a +-2g (raddoppio sensibilità)
  Wire1.beginTransmission(LSM9DS1_ACC_ADDR);
  Wire1.write(CTRL_REG6_XL);
  Wire1.write(ODR_119HZ_FS_2G);
  Wire1.endTransmission();

  // 2. Inizializzazione Microfono PDM
  PDM.onReceive(onPDMdata);
  PDM.setGain(PDM_GAIN);
  if (!PDM.begin(1, PDM_SAMPLE_RATE)) {
    Serial.println("Errore inizializzazione microfono PDM!");
    while (1);
  }
}

// ==========================================
// LOOP PRINCIPALE (Sincronizzato a 16 ms)
// ==========================================
void loop() {
  // Attende il completamento del blocco audio da 16 ms (8 campioni @ 500 Hz)
  if (newAudioReady) {
    noInterrupts();
    int count = chunkCount;
    int16_t localAudio[MAX_AUDIO_CHUNK];
    for (int i = 0; i < count; i++) {
      localAudio[i] = decimatedChunk[i];
    }
    newAudioReady = false;
    interrupts();

    // Lettura del nuovo campione dall'accelerometro se disponibile (il ciclo while assicura di leggere l'ultimo dato aggiornato)
    static float ax = 0.0f, ay = 0.0f, az = 1.0f;
    while (IMU.accelerationAvailable()) {
      IMU.readAcceleration(ax, ay, az);
      // La libreria scala assumendo +-4g: moltiplichiamo per 0.5 per il fondo scala +-2g
      ax *= 0.5f;
      ay *= 0.5f;
      az *= 0.5f;
    }

    unsigned long timestamp_ms = millis();

    // Invio pacchetto CSV: timestamp_ms,ax,ay,az,mic_1;mic_2;...;mic_8
    Serial.print(timestamp_ms);
    Serial.print(',');
    Serial.print(ax, 4);
    Serial.print(',');
    Serial.print(ay, 4);
    Serial.print(',');
    Serial.print(az, 4);
    Serial.print(',');

    for (int i = 0; i < count; i++) {
      Serial.print(localAudio[i]);
      if (i < count - 1) {
        Serial.print(';');
      }
    }
    Serial.println();
  }
}