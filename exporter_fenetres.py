# -*- coding: utf-8 -*-
"""
Prépare les données de test pour l'ESP32-S3.

Écrit le fichier cca_esp32/fenetres.h, qui contient :
  - les fenêtres d'EEG brutes (non filtrées) d'un sujet et d'un bloc,
    une par cible, sur les 8 électrodes, en microvolts ;
  - les 40 fréquences des cibles ;
  - les coefficients du filtre passe-bande et ses conditions initiales,
    pour que l'ESP32 filtre exactement comme scipy ;
  - la décision prise par le script Python pour chaque fenêtre, pour
    vérifier que la carte trouve la même chose.

Les réglages (électrodes, latence, filtre, harmoniques) sont repris de
cca_ssvep.py : les deux programmes font donc le même calcul.
"""

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt_zi, sosfiltfilt

import cca_ssvep as cca   # mêmes paramètres et mêmes fonctions que le calcul sur PC

# ---------------------------------------------------------------------------
# Choix des fenêtres à embarquer
# ---------------------------------------------------------------------------
SUJET = 1          # sujet dont on prend les fenêtres
BLOC = 0           # bloc 1 (Python compte à partir de 0)
DUREE_S = 1.0      # durée d'une fenêtre ; 1,0 s -> 320 ko de données dans la flash

SORTIE = Path(__file__).parent / "cca_esp32" / "fenetres.h"


def tableau_c(nom, valeurs, type_c="float"):
    """Écrit un tableau C à une dimension, 8 valeurs par ligne."""
    valeurs = np.asarray(valeurs).ravel()
    lignes = []
    for i in range(0, len(valeurs), 8):
        morceau = valeurs[i:i + 8]
        if type_c == "float":
            # notation scientifique : toujours un point décimal, donc un float C valide
            lignes.append("  " + ", ".join(f"{v:.8e}f" for v in morceau) + ",")
        else:
            lignes.append("  " + ", ".join(str(int(v)) for v in morceau) + ",")
    return f"static const {type_c} {nom}[{len(valeurs)}] = {{\n" + "\n".join(lignes) + "\n};\n"


def main():
    indices = cca.lire_indices_electrodes(cca.DOSSIER_DONNEES / "64-channels.loc", cca.ELECTRODES)
    freqs = cca.lire_frequences(cca.DOSSIER_DONNEES / "Freq_Phase.mat")
    data = cca.lire_sujet(cca.DOSSIER_SUJETS / f"S{SUJET}.mat", indices)   # (8, 1500, 40, 6)

    n = int(round(DUREE_S * cca.FS))
    debut = cca.DEBUT_STIM + int(round(cca.LATENCE_S * cca.FS))
    n_voies, n_cibles = data.shape[0], len(freqs)

    # Filtre : mêmes réglages que cca_ssvep.py
    sos = butter(cca.ORDRE_FILTRE, cca.BANDE_HZ, btype="bandpass", fs=cca.FS, output="sos")
    zi = sosfilt_zi(sos)                                   # conditions initiales (sections, 2)
    # Longueur de prolongement utilisée par défaut par scipy.signal.sosfiltfilt
    padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))

    # Fenêtres brutes, rangées fenetre[cible][voie][échantillon]
    fenetres = np.zeros((n_cibles, n_voies, n), dtype=np.float32)
    attendu = np.zeros(n_cibles, dtype=int)
    refs = [cca.signaux_reference(f, n, cca.FS, cca.N_HARMONIQUES) for f in freqs]
    for c in range(n_cibles):
        brute = data[:, debut:debut + n, c, BLOC]
        fenetres[c] = brute.astype(np.float32)
        attendu[c] = cca.decoder_fenetre(sosfiltfilt(sos, brute, axis=1), refs)

    justes = int((attendu == np.arange(n_cibles)).sum())
    print(f"S{SUJET}, bloc {BLOC + 1}, {DUREE_S} s : le PC trouve {justes}/{n_cibles} cibles justes.")

    SORTIE.parent.mkdir(exist_ok=True)
    with open(SORTIE, "w", encoding="utf-8") as f:
        f.write("// Fichier généré par exporter_fenetres.py : ne pas modifier à la main.\n")
        f.write(f"// Sujet S{SUJET}, bloc {BLOC + 1}, fenêtres de {DUREE_S} s, "
                f"électrodes {', '.join(cca.ELECTRODES)}.\n")
        f.write(f"// Décisions du PC : {justes}/{n_cibles} justes.\n\n#pragma once\n\n")
        f.write(f"#define N_VOIES   {n_voies}\n")
        f.write(f"#define N_ECH     {n}\n")
        f.write(f"#define N_CIBLES  {n_cibles}\n")
        f.write(f"#define N_HARM    {cca.N_HARMONIQUES}\n")
        f.write(f"#define N_REF     {2 * cca.N_HARMONIQUES}\n")
        f.write(f"#define FS_HZ     {cca.FS}\n")
        f.write(f"#define N_SOS     {len(sos)}\n")
        f.write(f"#define PADLEN    {padlen}\n\n")
        f.write(tableau_c("FREQS", freqs))
        f.write(tableau_c("SOS", sos))          # N_SOS lignes de 6 : b0 b1 b2 a0 a1 a2
        f.write(tableau_c("ZI", zi))            # N_SOS lignes de 2
        f.write(tableau_c("DECISION_PC", attendu, type_c="int"))
        f.write(tableau_c("FENETRES", fenetres))   # [cible][voie][échantillon], en µV
    print(f"Écrit : {SORTIE} ({fenetres.nbytes / 1000:.0f} ko de données EEG)")


if __name__ == "__main__":
    main()
