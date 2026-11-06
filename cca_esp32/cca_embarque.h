// cca_embarque.h : filtrage à phase nulle et CCA en C pur (float).
//
// Aucune dépendance à Arduino : le même fichier se compile sur PC pour
// vérifier les résultats, et sur l'ESP32-S3 pour la mesure de temps.
// À inclure APRÈS fenetres.h (qui définit N_VOIES, N_ECH, N_REF, etc.).
//
// Correspondance avec cca_ssvep.py :
//   filtfilt_voie()         <-> scipy.signal.sosfiltfilt (même prolongement
//                               impair, mêmes conditions initiales)
//   preparer_references()   <-> signaux_reference() + QR de Y
//   correlation_max()       <-> correlation_canonique()
//   decoder()               <-> decoder_fenetre()

#pragma once
#include <math.h>
#include <string.h>

#define N_EXT (N_ECH + 2 * PADLEN)   // longueur du signal prolongé

// ---------------------------------------------------------------------------
// 1. Filtrage à phase nulle (aller puis retour), comme sosfiltfilt
// ---------------------------------------------------------------------------

// Filtre en cascade de N_SOS sections du second ordre (forme directe II
// transposée, celle de scipy). z contient l'état de chaque section.
static void sosfilt_c(float *x, int n, float z[N_SOS][2]) {
  for (int i = 0; i < n; i++) {
    float v = x[i];
    for (int s = 0; s < N_SOS; s++) {
      const float *c = &SOS[6 * s];               // b0 b1 b2 a0 a1 a2
      float y = c[0] * v + z[s][0];
      z[s][0] = c[1] * v - c[4] * y + z[s][1];
      z[s][1] = c[2] * v - c[5] * y;
      v = y;
    }
    x[i] = v;
  }
}

// Filtre une voie de N_ECH échantillons. ext : tampon de travail de N_EXT.
static void filtfilt_voie(const float *entree, float *sortie, float *ext) {
  // Prolongement impair aux deux bouts, pour limiter les effets de bord
  for (int i = 0; i < PADLEN; i++) ext[i] = 2.0f * entree[0] - entree[PADLEN - i];
  memcpy(ext + PADLEN, entree, N_ECH * sizeof(float));
  for (int i = 0; i < PADLEN; i++)
    ext[PADLEN + N_ECH + i] = 2.0f * entree[N_ECH - 1] - entree[N_ECH - 2 - i];

  float z[N_SOS][2];
  // Aller : état initial = ZI x premier échantillon
  for (int s = 0; s < N_SOS; s++) { z[s][0] = ZI[2*s] * ext[0]; z[s][1] = ZI[2*s+1] * ext[0]; }
  sosfilt_c(ext, N_EXT, z);

  // Retour : on retourne le signal, on refiltre, on le remet à l'endroit
  for (int i = 0, j = N_EXT - 1; i < j; i++, j--) { float t = ext[i]; ext[i] = ext[j]; ext[j] = t; }
  for (int s = 0; s < N_SOS; s++) { z[s][0] = ZI[2*s] * ext[0]; z[s][1] = ZI[2*s+1] * ext[0]; }
  sosfilt_c(ext, N_EXT, z);
  for (int i = 0; i < N_ECH; i++) sortie[i] = ext[N_EXT - 1 - PADLEN - i];
}

// ---------------------------------------------------------------------------
// 2. Outils d'algèbre linéaire
// ---------------------------------------------------------------------------

// Retire la moyenne de chacune des m lignes (longueur N_ECH).
static void centrer(float *A, int m) {
  for (int r = 0; r < m; r++) {
    float s = 0.0f;
    for (int i = 0; i < N_ECH; i++) s += A[r * N_ECH + i];
    s /= N_ECH;
    for (int i = 0; i < N_ECH; i++) A[r * N_ECH + i] -= s;
  }
}

// Orthonormalise les m lignes de A (Gram-Schmidt modifié). Elles engendrent
// le même espace que la matrice Q de numpy.linalg.qr : les corrélations
// canoniques sont donc les mêmes.
static void orthonormaliser(float *A, int m) {
  for (int k = 0; k < m; k++) {
    float *ak = A + k * N_ECH;
    for (int j = 0; j < k; j++) {
      const float *aj = A + j * N_ECH;
      float p = 0.0f;
      for (int i = 0; i < N_ECH; i++) p += ak[i] * aj[i];
      for (int i = 0; i < N_ECH; i++) ak[i] -= p * aj[i];
    }
    float norme = 0.0f;
    for (int i = 0; i < N_ECH; i++) norme += ak[i] * ak[i];
    norme = sqrtf(norme);
    if (norme > 1e-20f) for (int i = 0; i < N_ECH; i++) ak[i] /= norme;
  }
}

// Plus grande valeur propre d'une matrice symétrique N_VOIES x N_VOIES
// (méthode de Jacobi). S est modifiée.
static float valeur_propre_max(float S[N_VOIES][N_VOIES]) {
  for (int balayage = 0; balayage < 30; balayage++) {
    float hors = 0.0f;
    for (int p = 0; p < N_VOIES; p++)
      for (int q = p + 1; q < N_VOIES; q++) hors += S[p][q] * S[p][q];
    if (hors < 1e-12f) break;
    for (int p = 0; p < N_VOIES; p++) {
      for (int q = p + 1; q < N_VOIES; q++) {
        if (fabsf(S[p][q]) < 1e-12f) continue;
        float theta = (S[q][q] - S[p][p]) / (2.0f * S[p][q]);
        float t = (theta >= 0 ? 1.0f : -1.0f) / (fabsf(theta) + sqrtf(theta * theta + 1.0f));
        float c = 1.0f / sqrtf(t * t + 1.0f), s = t * c;
        for (int k = 0; k < N_VOIES; k++) {          // rotation des colonnes p et q
          float skp = S[k][p], skq = S[k][q];
          S[k][p] = c * skp - s * skq;
          S[k][q] = s * skp + c * skq;
        }
        for (int k = 0; k < N_VOIES; k++) {          // rotation des lignes p et q
          float spk = S[p][k], sqk = S[q][k];
          S[p][k] = c * spk - s * sqk;
          S[q][k] = s * spk + c * sqk;
        }
      }
    }
  }
  float lmax = S[0][0];
  for (int k = 1; k < N_VOIES; k++) if (S[k][k] > lmax) lmax = S[k][k];
  return lmax;
}

// ---------------------------------------------------------------------------
// 3. CCA
// ---------------------------------------------------------------------------

// Fabrique et orthonormalise les références de toutes les cibles, une fois
// pour toutes au démarrage (elles ne dépendent pas de l'EEG).
// Qy : N_CIBLES x N_REF x N_ECH floats.
static void preparer_references(float *Qy) {
  for (int c = 0; c < N_CIBLES; c++) {
    float *Y = Qy + (size_t)c * N_REF * N_ECH;
    for (int h = 1; h <= N_HARM; h++) {
      for (int i = 0; i < N_ECH; i++) {
        double t = (double)i / FS_HZ;                // double ici seulement : calcul au démarrage
        double a = 2.0 * M_PI * h * FREQS[c] * t;
        Y[(2 * (h - 1)) * N_ECH + i]     = (float)sin(a);
        Y[(2 * (h - 1) + 1) * N_ECH + i] = (float)cos(a);
      }
    }
    centrer(Y, N_REF);
    orthonormaliser(Y, N_REF);
  }
}

// Plus grande corrélation canonique entre l'EEG orthonormalisé Qx
// (N_VOIES x N_ECH) et les références orthonormalisées Qy d'une cible.
// rho = plus grande valeur singulière de M = Qx Qy^T, soit la racine de la
// plus grande valeur propre de M M^T.
static float correlation_max(const float *Qx, const float *Qyc) {
  float M[N_VOIES][N_REF];
  for (int a = 0; a < N_VOIES; a++)
    for (int b = 0; b < N_REF; b++) {
      float p = 0.0f;
      const float *xa = Qx + a * N_ECH, *yb = Qyc + b * N_ECH;
      for (int i = 0; i < N_ECH; i++) p += xa[i] * yb[i];
      M[a][b] = p;
    }
  float S[N_VOIES][N_VOIES];
  for (int a = 0; a < N_VOIES; a++)
    for (int b = 0; b < N_VOIES; b++) {
      float p = 0.0f;
      for (int k = 0; k < N_REF; k++) p += M[a][k] * M[b][k];
      S[a][b] = p;
    }
  float l = valeur_propre_max(S);
  return l > 0.0f ? sqrtf(l) : 0.0f;
}

// Décide la cible d'une fenêtre DÉJÀ FILTRÉE (X : N_VOIES x N_ECH, modifiée).
// rho_max reçoit la meilleure corrélation.
static int decoder(float *X, const float *Qy, float *rho_max) {
  centrer(X, N_VOIES);
  orthonormaliser(X, N_VOIES);
  int meilleure = 0;
  float best = -1.0f;
  for (int c = 0; c < N_CIBLES; c++) {
    float r = correlation_max(X, Qy + (size_t)c * N_REF * N_ECH);
    if (r > best) { best = r; meilleure = c; }
  }
  *rho_max = best;
  return meilleure;
}
