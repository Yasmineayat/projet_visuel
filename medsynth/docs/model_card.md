# Fiche des modeles

| | CVAE | cGAN |
|---|---|---|
| Donnees | DermaMNIST (train officiel) 64x64 | idem |
| Conditionnement | etiquette one-hot (encodeur + decodeur) | embedding d'etiquette (generateur) + discriminateur a projection |
| Perte | L1 + beta*KL (warm-up) | hinge, spectral norm sur D |
| Usage prevu | recherche / enseignement : augmentation d'une classe rare | idem |
| Hors usage | diagnostic, publication d'images comme reelles | idem |
| Limites | images floues, diversite limitee | instabilite, mode collapse possible |

A completer avec vos resultats (FID/KID, TSTR, memorisation).
