// cca_esp32.ino : mesure du temps de calcul d'une décision SSVEP (filtrage +
// CCA) sur l'ESP32-S3, avec des fenêtres rejouées du jeu de Tsinghua.
//
// Réglages de l'IDE Arduino (menu Outils) :
//   Carte            : ESP32S3 Dev Module
//   CPU Frequency    : 240MHz (WiFi)
//   PSRAM            : OPI PSRAM
//   Flash Size       : 16MB (128Mb)
//   USB CDC On Boot  : Enabled si tu branches le port USB natif de la carte
//                      (sinon rien ne s'affiche dans le moniteur série)
// Moniteur série : 115200 bauds.
//

#include <Arduino.h>
#include <esp_timer.h>
#include <esp_heap_caps.h>

#include "fenetres.h"      // données et paramètres (généré par exporter_fenetres.py)
#include "cca_embarque.h"  // filtrage et CCA

static float *Qy = nullptr;   // références orthonormalisées, en PSRAM
static float *X = nullptr;    // fenêtre en cours, 8 voies, en RAM interne
static float *ext = nullptr;  // tampon du filtre, en RAM interne

static void afficher_memoire(const char *moment) {
  Serial.printf("[%s] RAM interne libre : %u octets | PSRAM libre : %u octets\n", moment,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

void setup() {
  Serial.begin(115200);
  delay(2000);   // laisse le temps d'ouvrir le moniteur série

  Serial.println("\n=== IFRI-BCI : mesure CCA sur ESP32-S3 ===");
  Serial.printf("CPU : %u MHz | PSRAM détectée : %u octets\n",
                (unsigned)getCpuFrequencyMhz(), (unsigned)ESP.getPsramSize());
#if defined(__OPTIMIZE_SIZE__)
  Serial.println("Compilation : optimisation pour la taille (-Os)");
#elif defined(__OPTIMIZE__)
  Serial.println("Compilation : optimisation pour la vitesse (-O1/-O2/-O3)");
#else
  Serial.println("Compilation : sans optimisation (-O0)");
#endif
  Serial.printf("Fenêtres : %d cibles, %d voies, %d échantillons (%.2f s)\n",
                N_CIBLES, N_VOIES, N_ECH, (float)N_ECH / FS_HZ);
  afficher_memoire("démarrage");

  const size_t taille_qy = (size_t)N_CIBLES * N_REF * N_ECH * sizeof(float);
  Qy  = (float *)heap_caps_malloc(taille_qy, MALLOC_CAP_SPIRAM);
  X   = (float *)heap_caps_malloc(N_VOIES * N_ECH * sizeof(float), MALLOC_CAP_INTERNAL);
  ext = (float *)heap_caps_malloc(N_EXT * sizeof(float), MALLOC_CAP_INTERNAL);
  if (!Qy || !X || !ext) {
    Serial.println("ERREUR : allocation impossible. Vérifie « PSRAM : OPI PSRAM » dans Outils.");
    while (true) delay(1000);
  }
  Serial.printf("Références : %u octets en PSRAM | fenêtre + filtre : %u octets en RAM interne\n",
                (unsigned)taille_qy, (unsigned)((N_VOIES * N_ECH + N_EXT) * sizeof(float)));

  int64_t t0 = esp_timer_get_time();
  preparer_references(Qy);
  Serial.printf("Préparation des références (une fois, au démarrage) : %.1f ms\n",
                (esp_timer_get_time() - t0) / 1000.0);
  afficher_memoire("après allocation");

  // -------------------------------------------------------------------------
  // Une décision par fenêtre, chronométrée en deux parties
  // -------------------------------------------------------------------------
  Serial.println("\ncible | PC | ESP32 | rho    | filtrage (ms) | CCA (ms) | total (ms)");
  double somme_f = 0, somme_c = 0, tmin = 1e9, tmax = 0;
  int justes = 0, concordants = 0;

  for (int c = 0; c < N_CIBLES; c++) {
    const float *brute = FENETRES + (size_t)c * N_VOIES * N_ECH;

    int64_t ta = esp_timer_get_time();
    for (int v = 0; v < N_VOIES; v++) filtfilt_voie(brute + v * N_ECH, X + v * N_ECH, ext);
    int64_t tb = esp_timer_get_time();
    float rho;
    int decision = decoder(X, Qy, &rho);
    int64_t tc = esp_timer_get_time();

    double tf = (tb - ta) / 1000.0, tcca = (tc - tb) / 1000.0, tt = tf + tcca;
    somme_f += tf; somme_c += tcca;
    if (tt < tmin) tmin = tt;
    if (tt > tmax) tmax = tt;
    if (decision == c) justes++;
    if (decision == DECISION_PC[c]) concordants++;
    Serial.printf("%5d | %2d | %5d | %.4f | %13.2f | %8.2f | %10.2f\n",
                  c, DECISION_PC[c], decision, rho, tf, tcca, tt);
  }

  double moy_f = somme_f / N_CIBLES, moy_c = somme_c / N_CIBLES;
  Serial.println("\n=== Bilan ===");
  Serial.printf("Temps moyen par décision : %.2f ms (filtrage %.2f ms, soit %.0f %% ; CCA %.2f ms)\n",
                moy_f + moy_c, moy_f, 100.0 * moy_f / (moy_f + moy_c), moy_c);
  Serial.printf("Temps min / max : %.2f / %.2f ms\n", tmin, tmax);
  Serial.printf("Cibles justes : %d / %d | Décisions identiques au PC : %d / %d\n",
                justes, N_CIBLES, concordants, N_CIBLES);
  afficher_memoire("fin");
}

void loop() {
  delay(1000);
}
