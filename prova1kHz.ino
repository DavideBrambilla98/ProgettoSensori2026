// INCLUSIONE LIBRERIE HARDWARE
#include <Arduino_LSM9DS1.h> // Libreria ufficiale per l'IMU a 9 assi (accelerometro, giroscopio, magnetometro)
#include <PDM.h>             // Libreria per il microfono digitale
#include <Wire.h>            // Libreria per la comunicazione I2C (usata per configurare i registri interni dell'IMU)

// PARAMETRI DI ACQUISIZIONE E DECIMAZIONE
const int PDM_SAMPLE_RATE    = 16000; // Frequenza di campionamento nativa del microfono: 16.000 campioni al secondo (16 kHz)
const int PDM_GAIN           = 30;    // Guadagno digitale del microfono (default = 20): aumentato a 30 per captare meglio i toni cardiaci
const int DECIMATION_FACTOR  = 32;    // Fattore di sottocampionamento: fa la media di 32 campioni (16000 Hz / 32 = 500 Hz effettivi)
const int PDM_BUFFER_SAMPLES = 256;   // Dimensione del buffer hardware PDM: 256 campioni a 16 kHz corrispondono a 16 millisecondi esatti
const int MAX_AUDIO_CHUNK    = PDM_BUFFER_SAMPLES / DECIMATION_FACTOR; // Numero di campioni decimati per pacchetto: 256 / 32 = 8 campioni

// REGISTRI INTERNI IMU LSM9DS1
const uint8_t LSM9DS1_ACC_ADDR  = 0x6B; // Indirizzo I2C dell'accelerometro/giroscopio sul bus interno Wire1 della Nano 33 BLE Sense
const uint8_t CTRL_REG6_XL      = 0x20; // Indirizzo del registro di controllo che regola frequenza (ODR) e fondo scala (FS) dell'accelerometro
const uint8_t ODR_119HZ_FS_2G   = 0x60; // Valore esadecimale: imposta ODR = 119 Hz e fondo scala = +-2g

// BUFFER CONDIVISI TRA INTERRUPT E LOOP
short pdmBuffer[PDM_BUFFER_SAMPLES];              // Buffer temporaneo dove la libreria PDM copia i campioni grezzi a 16-bit (2 byte ciascuno)
volatile int16_t decimatedChunk[MAX_AUDIO_CHUNK]; // Array volatile (modificato dall'interrupt) che contiene gli 8 campioni decimati a 500 Hz
volatile int chunkCount = 0;                      // Contatore volatile del numero di campioni effettivamente pronti in decimatedChunk
volatile bool newAudioReady = false;              // Flag booleano volatile: diventa 'true' ogni 16 ms quando un nuovo pacchetto audio è pronto

// CALLBACK INTERRUPT MICROFONO (eseguita ogni 16 ms)
void onPDMdata() {
  int bytesAvailable = PDM.available(); // Controlla quanti byte sono arrivati nel buffer hardware del microfono PDM
  if (bytesAvailable <= 0) return;      // Se non ci sono dati disponibili, esce subito dalla funzione

  if (bytesAvailable > (int)sizeof(pdmBuffer)) { // Controllo di sicurezza anti-overflow: evita di leggere più byte della capienza di pdmBuffer
    bytesAvailable = sizeof(pdmBuffer);          // Limita i byte da leggere alla dimensione massima del buffer (512 byte = 256 short)
  }

  PDM.read(pdmBuffer, bytesAvailable);  // Trasferisce i dati audio grezzi dal buffer hardware PDM all'array pdmBuffer
  int samplesRead = bytesAvailable / 2; // Calcola il numero di campioni letti (ogni campione audio 'short' occupa 2 byte)
  int blocks = samplesRead / DECIMATION_FACTOR; // Calcola quanti blocchi completi da 32 campioni sono stati letti (tipicamente 256 / 32 = 8)
  if (blocks > MAX_AUDIO_CHUNK) {       // Ulteriore controllo di sicurezza per non superare la dimensione di decimatedChunk
    blocks = MAX_AUDIO_CHUNK;
  }

  // Filtro anti-aliasing a media mobile (Boxcar) e sottocampionamento da 16 kHz a 500 Hz
  for (int i = 0; i < blocks; i++) {            // Cicla su ciascuno degli 8 blocchi
    long sum = 0;                               // Accumulatore a 32-bit ('long') per evitare overflow durante la somma di 32 valori a 16-bit
    int offset = i * DECIMATION_FACTOR;         // Calcola l'indice di partenza del blocco corrente all'interno di pdmBuffer
    for (int j = 0; j < DECIMATION_FACTOR; j++) { // Somma 32 campioni consecutivi a 16 kHz
      sum += pdmBuffer[offset + j];
    }
    decimatedChunk[i] = (int16_t)(sum / DECIMATION_FACTOR); // Calcola la media e salva il campione audio bipolare decimato a 500 Hz
  }

  chunkCount = blocks;      // Memorizza quanti campioni decimati sono stati prodotti (8)
  newAudioReady = true;     // Segnala al loop() principale che il blocco da 16 ms è pronto per l'invio via USB
}

// SETUP (eseguito una sola volta all'avvio)
void setup() {
  Serial.begin(115200); // Avvia la comunicazione seriale USB a 115.200 baud
  while (!Serial);      // Attende che il PC apra effettivamente la porta seriale prima di iniziare a trasmettere

  // 1. Inizializzazione IMU (Accelerometro)
  if (!IMU.begin()) {                                      // Inizializza il sensore inerziale LSM9DS1
    Serial.println("Errore inizializzazione IMU!");        // Stampa un messaggio di errore se il sensore non risponde
    while (1);                                             // Blocca l'esecuzione in un ciclo infinito in caso di guasto hardware
  }

  // Impostazione manuale del fondo scala dell'accelerometro a +-2g (raddoppia la risoluzione rispetto al +-4g di default)
  Wire1.beginTransmission(LSM9DS1_ACC_ADDR); // Apre la comunicazione I2C sul bus interno Wire1 verso l'accelerometro (0x6B)
  Wire1.write(CTRL_REG6_XL);                 // Seleziona il registro di configurazione CTRL_REG6_XL (0x20)
  Wire1.write(ODR_119HZ_FS_2G);              // Scrive 0x60 per impostare frequenza 119 Hz e sensibilità massima +-2g
  Wire1.endTransmission();                   // Chiude e conferma la trasmissione I2C

  // 2. Inizializzazione Microfono PDM
  PDM.onReceive(onPDMdata);                  // Registra 'onPDMdata' come funzione di interrupt da chiamare automaticamente ogni volta che il buffer è pieno
  PDM.setGain(PDM_GAIN);                     // Applica il guadagno digitale impostato (30)
  if (!PDM.begin(1, PDM_SAMPLE_RATE)) {      // Avvia il microfono in modalità mono (1 canale) a 16.000 Hz
    Serial.println("Errore inizializzazione microfono PDM!"); // Stampa errore se l'avvio del microfono fallisce
    while (1);                               // Blocca il programma in caso di errore
  }
}

// LOOP PRINCIPALE (Sincronizzato a 16 ms -> ~62.5 Hz)
void loop() {
  // Esegue il blocco solo quando l'interrupt del microfono ha completato 8 nuovi campioni (ogni 16 ms)
  if (newAudioReady) {
    noInterrupts();                               // Disabilita temporaneamente gli interrupt per copiare i dati condivisi in modo atomico e sicuro
    int count = chunkCount;                       // Copia localmente il numero di campioni audio disponibili
    int16_t localAudio[MAX_AUDIO_CHUNK];          // Crea un array locale sullo stack per non bloccare il buffer dell'interrupt
    for (int i = 0; i < count; i++) {             // Copia gli 8 campioni audio dal buffer volatile a quello locale
      localAudio[i] = decimatedChunk[i];
    }
    newAudioReady = false;                        // Resetta il flag in attesa del prossimo pacchetto da 16 ms
    interrupts();                                 // Riabilita immediatamente gli interrupt per non perdere dati audio dal microfono

    // Lettura accelerometro (variabili 'static' mantengono l'ultimo valore letto tra un ciclo e l'altro)
    static float ax = 0.0f, ay = 0.0f, az = 1.0f;
    while (IMU.accelerationAvailable()) {         // Svuota tutti i campioni accumulati nel buffer FIFO dell'IMU fino al più recente
      IMU.readAcceleration(ax, ay, az);           // Legge le tre componenti di accelerazione (x, y, z)
      // La libreria Arduino_LSM9DS1 scala i valori assumendo +-4g: avendo impostato +-2g nel registro, dividiamo per 2 per ottenere il valore fisico reale in unità 'g'
      ax *= 0.5f;
      ay *= 0.5f;
      az *= 0.5f;
    }

    unsigned long timestamp_ms = millis();        // Acquisisce il timestamp corrente in millisecondi dall'avvio della scheda

    // Invio pacchetto formattato in CSV su seriale: timestamp_ms,ax,ay,az,mic_1;mic_2;...;mic_8
    Serial.print(timestamp_ms);                   // Stampa il timestamp in ms
    Serial.print(',');                            // Separatore colonna CSV
    Serial.print(ax, 4);                          // Stampa accelerazione asse X con 4 cifre decimali
    Serial.print(',');                            // Separatore colonna CSV
    Serial.print(ay, 4);                          // Stampa accelerazione asse Y con 4 cifre decimali
    Serial.print(',');                            // Separatore colonna CSV
    Serial.print(az, 4);                          // Stampa accelerazione asse Z con 4 cifre decimali
    Serial.print(',');                            // Separatore prima del blocco audio

    for (int i = 0; i < count; i++) {             // Stampa gli 8 campioni audio decimati separati da punto e virgola ';'
      Serial.print(localAudio[i]);                // Valore intero bipolare (positivo/negativo) del campione audio i-esimo
      if (i < count - 1) {                        // Aggiunge ';' tra un campione e il successivo, ma non dopo l'ultimo
        Serial.print(';');
      }
    }
    Serial.println();                             // Invia il carattere di fine riga (\r\n) per chiudere il pacchetto CSV
  }
}