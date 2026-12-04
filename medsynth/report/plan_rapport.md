# Plan du rapport (6 a 8 pages)
1. Introduction et objectif (0,5 p) : pourquoi generer des images medicales, probleme des classes rares.
2. Donnees (0,5 p) : DermaMNIST, distribution des classes, decoupage, licence.
3. Methodes (1,5 p) : CVAE (perte L1+KL), cGAN (hinge, projection, spectral norm), classifieur.
4. Protocole (1 p) : baseline, ajout de synthetique (0/100/300/600), TSTR, memorisation, 3 graines.
5. Resultats (2 p) : grille d'images, FID/KID, courbe rappel classe rare, tableau TSTR, paires de plus proches voisins.
6. Discussion (1 p) : le synthetique aide-t-il ? CVAE vs GAN ? limites (flou, collapse, une seule modalite).
7. Ethique (0,5 p) : voir docs/ethics.md.
8. Conclusion, references (MedMNIST v2, HAM10000, Miyato & Koyama 2018, Kingma & Welling 2014).
