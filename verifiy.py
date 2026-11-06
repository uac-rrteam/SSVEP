# -*- coding: utf-8 -*-
"""
Vérifie l'intégrité des 35 fichiers sujets du jeu de Tsinghua.

Pour chaque fichier S1.mat ... S35.mat, le script contrôle :
  1. que le fichier existe ;
  2. sa taille (les fichiers corrects font environ 105 Mo) ;
  3. qu'il se charge sans erreur (un téléchargement abîmé échoue ici) ;
  4. que le tableau « data » a la forme (64, 1500, 40, 6) ;
  5. qu'il ne contient ni valeur manquante (NaN) ni infinie ;
  6. il calcule aussi l'empreinte MD5, à comparer avec celle affichée
     par Zenodo si tu veux une preuve formelle.

À la fin, il affiche la liste des fichiers à retélécharger.
"""

import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

# Dossier qui contient S1.mat ... S35.mat
DOSSIER_SUJETS = Path(__file__).parent / "subject"

FORME_ATTENDUE = (64, 1500, 40, 6)
TAILLE_MIN_MO, TAILLE_MAX_MO = 95, 115    # marge autour des ~105 Mo observés


def empreinte_md5(fichier):
    """Calcule l'empreinte MD5 en lisant le fichier par morceaux de 1 Mo."""
    h = hashlib.md5()
    with open(fichier, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()


def verifier(fichier):
    """Retourne (ok, message) pour un fichier."""
    if not fichier.exists():
        return False, "absent"

    taille_mo = fichier.stat().st_size / 1e6
    if not TAILLE_MIN_MO <= taille_mo <= TAILLE_MAX_MO:
        return False, f"taille anormale : {taille_mo:.1f} Mo"

    try:
        data = loadmat(fichier)["data"]
    except Exception as erreur:          # fichier abîmé ou mauvais format
        return False, f"illisible : {erreur}"

    if data.shape != FORME_ATTENDUE:
        return False, f"forme {data.shape} au lieu de {FORME_ATTENDUE}"

    if not np.all(np.isfinite(data)):
        return False, "contient des NaN ou des valeurs infinies"

    return True, f"{taille_mo:.1f} Mo  md5 {empreinte_md5(fichier)}"


def main():
    a_refaire = []
    for s in range(1, 36):
        fichier = DOSSIER_SUJETS / f"S{s}.mat"
        ok, message = verifier(fichier)
        print(f"S{s:<2}  {'OK    ' if ok else 'ÉCHEC '} {message}")
        if not ok:
            a_refaire.append(s)

    print()
    if a_refaire:
        print("À retélécharger :", ", ".join(f"S{s}" for s in a_refaire))
    else:
        print("Les 35 fichiers sont lisibles et ont la bonne forme.")


if __name__ == "__main__":
    main()