# -*- coding: utf-8 -*-
"""
IFRI-BCI : décodage SSVEP par CCA, hors ligne, sur le jeu public de Tsinghua
(Wang et al., « A Benchmark Dataset for SSVEP-Based Brain-Computer
Interfaces », IEEE TNSRE, 2017).

Étapes:
  1. charge les fichiers S1.mat, S2.mat, ... présents dans DOSSIER_DONNEES ;
  2. garde les 8 électrodes du montage IFRI-BCI ;
  3. pour chaque essai, découpe une fenêtre de signal après le début
     de la stimulation ;
  4. filtre cette fenêtre (passe-bande) ;
  5. applique la CCA : compare la fenêtre à des sinus et cosinus de
     chacune des 40 fréquences, la plus corrélée est la réponse ;
  6. compare à la vraie cible, calcule la précision et le débit
     d'information (formule de Wolpaw) ;
  7. recommence pour chaque durée de fenêtre ;
  8. écrit les résultats dans un fichier CSV et trace la courbe.

"""

import csv
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

# ---------------------------------------------------------------------------
# 1. PARAMÈTRES (tout ce qu'on peut vouloir changer est ici)
# ---------------------------------------------------------------------------

# Dossier qui contient Freq_Phase.mat et 64-channels.loc.
# Path(__file__).parent = le dossier où se trouve ce script.
DOSSIER_DONNEES = Path(__file__).parent

# Dossier qui contient S1.mat ... S35.mat
DOSSIER_SUJETS = DOSSIER_DONNEES / "subject"

# Sujets à traiter. Mise au point : [1, 2]. Résultat final : range(1, 36).
SUJETS = range(1, 36)

# Les 8 électrodes du montage IFRI-BCI (doivent exister dans 64-channels.loc).
ELECTRODES = ["PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2"]

FS = 250  # fréquence d'échantillonnage des fichiers (Readme : 250 Hz)

# Début de la stimulation dans chaque essai : 0,5 s d'indice visuel
# (Readme), soit 0,5 x 250 = 125 échantillons.
DEBUT_STIM = 125

# Délai de la réponse visuelle : le cerveau ne réagit pas instantanément.
# 0,14 s est la valeur souvent utilisée avec ce jeu de données
LATENCE_S = 0.14

# Durées de fenêtre testées, en secondes.
DUREES_S = [0.5, 1.0, 1.5, 2.0]

# Nombre d'harmoniques dans les signaux de référence (fondamentale + 4).
# Avec 15,8 Hz x 5 = 79 Hz, on reste sous la fréquence de Nyquist (125 Hz).
N_HARMONIQUES = 5

# Filtre passe-bande appliqué à chaque fenêtre.
BANDE_HZ = (6.0, 90.0)
ORDRE_FILTRE = 4

# Temps de déplacement du regard, ajouté à la fenêtre dans le calcul du
# débit (dans ce jeu, l'indice dure 0,5 s).
TEMPS_REGARD_S = 0.5


# ---------------------------------------------------------------------------
# 2. LECTURE DES FICHIERS
# ---------------------------------------------------------------------------

def lire_indices_electrodes(fichier_loc, noms):
    """Retourne les indices Python (à partir de 0) des électrodes demandées.

    Chaque ligne de 64-channels.loc contient : numéro, angle, rayon, nom.
    Le numéro commence à 1, d'où le « - 1 ».
    """
    numero_par_nom = {}
    with open(fichier_loc, encoding="latin-1") as f:
        for ligne in f:
            morceaux = ligne.split()          # découpe sur espaces ou tabulations
            if len(morceaux) == 4:
                numero, _, _, nom = morceaux
                numero_par_nom[nom.upper()] = int(numero) - 1
    return [numero_par_nom[nom.upper()] for nom in noms]


def lire_frequences(fichier_freq):
    """Retourne les 40 fréquences des cibles, dans l'ordre des cibles."""
    contenu = loadmat(fichier_freq)
    return contenu["freqs"].ravel()           # (1, 40) -> (40,)


def lire_sujet(fichier_sujet, indices):
    """Retourne data[voie, temps, cible, bloc] réduit aux électrodes choisies."""
    data = loadmat(fichier_sujet)["data"]     # forme (64, 1500, 40, 6)
    return data[indices, :, :, :]             # forme (8, 1500, 40, 6)


# ---------------------------------------------------------------------------
# 3. TRAITEMENT
# ---------------------------------------------------------------------------

def signaux_reference(freq, n_echantillons, fs, n_harm):
    """Sinus et cosinus de freq et de ses harmoniques.

    Retourne un tableau (2 x n_harm, n_echantillons). C'est le « modèle » de
    ce que l'EEG devrait contenir si la personne regarde cette cible.
    """
    t = np.arange(n_echantillons) / fs
    lignes = []
    for h in range(1, n_harm + 1):
        lignes.append(np.sin(2 * np.pi * h * freq * t))
        lignes.append(np.cos(2 * np.pi * h * freq * t))
    return np.array(lignes)


def correlation_canonique(X, Y):
    """Plus grande corrélation canonique entre X et Y.

    X : (voies, temps), Y : (références, temps).
    Méthode : on centre, on rend chaque groupe orthonormé (décomposition QR),
    puis la plus grande valeur singulière du produit des deux bases est
    la corrélation cherchée. Résultat entre 0 et 1.
    """
    X = X - X.mean(axis=1, keepdims=True)
    Y = Y - Y.mean(axis=1, keepdims=True)
    Qx, _ = np.linalg.qr(X.T)                 # base orthonormée de l'EEG
    Qy, _ = np.linalg.qr(Y.T)                 # base orthonormée des références
    valeurs = np.linalg.svd(Qx.T @ Qy, compute_uv=False)
    return valeurs[0]


def decoder_fenetre(fenetre, references):
    """Retourne l'indice de la cible dont la référence est la plus corrélée."""
    scores = [correlation_canonique(fenetre, Y) for Y in references]
    return int(np.argmax(scores))


def debit_wolpaw(precision, n_cibles, duree_s):
    """Débit d'information en bits/min (Wolpaw et al., 2002).

    B = log2(N) + P log2(P) + (1 - P) log2((1 - P) / (N - 1)), en bits par
    décision, puis ramené à la minute avec la durée d'une décision.
    """
    N, P = n_cibles, precision
    if P <= 1.0 / N:          # convention : pas mieux que le hasard -> 0
        return 0.0
    B = np.log2(N) + P * np.log2(P)
    if P < 1.0:
        B += (1 - P) * np.log2((1 - P) / (N - 1))
    return B * 60.0 / duree_s


# ---------------------------------------------------------------------------
# 4. BOUCLE PRINCIPALE
# ---------------------------------------------------------------------------

def main():
    indices = lire_indices_electrodes(DOSSIER_DONNEES / "64-channels.loc", ELECTRODES)
    freqs = lire_frequences(DOSSIER_DONNEES / "Freq_Phase.mat")
    n_cibles = len(freqs)
    print("Indices des électrodes :", dict(zip(ELECTRODES, indices)))

    filtre = butter(ORDRE_FILTRE, BANDE_HZ, btype="bandpass", fs=FS, output="sos")
    debut = DEBUT_STIM + int(round(LATENCE_S * FS))   # 125 + 35 = 160

    resultats = []   # une ligne par (sujet, durée)
    for s in SUJETS:
        data = lire_sujet(DOSSIER_SUJETS / f"S{s}.mat", indices)
        n_blocs = data.shape[3]

        for duree in DUREES_S:
            n = int(round(duree * FS))                        # échantillons
            refs = [signaux_reference(f, n, FS, N_HARMONIQUES) for f in freqs]
            justes, total = 0, 0
            t0 = time.perf_counter()

            for cible in range(n_cibles):
                for bloc in range(n_blocs):
                    fenetre = data[:, debut:debut + n, cible, bloc]
                    fenetre = sosfiltfilt(filtre, fenetre, axis=1)
                    if decoder_fenetre(fenetre, refs) == cible:
                        justes += 1
                    total += 1

            ms_par_decision = (time.perf_counter() - t0) / total * 1000
            precision = justes / total
            itr = debit_wolpaw(precision, n_cibles, duree + TEMPS_REGARD_S)
            resultats.append({"sujet": s, "duree_s": duree,
                              "precision": precision, "itr_bits_min": itr,
                              "ms_par_decision_pc": ms_par_decision})
            print(f"S{s:<2}  {duree:.1f} s  précision {precision*100:5.1f} %  "
                  f"débit {itr:6.1f} bits/min  ({ms_par_decision:.1f} ms/décision sur PC)")

    # Moyenne sur les sujets, pour chaque durée
    print("\nMoyenne sur", len(SUJETS), "sujet(s) :")
    moyennes = []
    for duree in DUREES_S:
        lignes = [r for r in resultats if r["duree_s"] == duree]
        p = np.mean([r["precision"] for r in lignes])
        i = np.mean([r["itr_bits_min"] for r in lignes])
        moyennes.append((duree, p, i))
        print(f"  {duree:.1f} s  précision {p*100:5.1f} %  débit {i:6.1f} bits/min")

    # Fichier CSV, lisible dans Excel ou LibreOffice
    with open(DOSSIER_DONNEES / "resultats_cca.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=resultats[0].keys(), delimiter=";")
        ecrivain.writeheader()
        ecrivain.writerows(resultats)

    # Courbe précision et débit selon la durée de fenêtre
    try:
        import matplotlib.pyplot as plt
        d = [m[0] for m in moyennes]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
        a1.plot(d, [m[1] * 100 for m in moyennes], "o-")
        a1.set_xlabel("Durée de fenêtre (s)")
        a1.set_ylabel("Précision (%)")
        a1.set_ylim(0, 100)
        a1.grid(alpha=0.3)
        a2.plot(d, [m[2] for m in moyennes], "o-")
        a2.set_xlabel("Durée de fenêtre (s)")
        a2.set_ylabel("Débit (bits/min)")
        a2.set_ylim(bottom=0)
        a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(DOSSIER_DONNEES / "courbe_cca.png", dpi=200)
        print("\nFigure enregistrée : courbe_cca.png")
    except ImportError:
        print("\nmatplotlib absent : pas de figure (pip install matplotlib).")


if __name__ == "__main__":
    main()