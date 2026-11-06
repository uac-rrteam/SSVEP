from scipy.io import loadmat
fichier = loadmat("S2.mat")

print(fichier["data"].shape)