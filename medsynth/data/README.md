# Donnees

Aucune donnee n'est versionnee. DermaMNIST (MedMNIST+) est telechargee automatiquement par
`medmnist` dans `data/raw/` au premier lancement (`src/data.py`).

| Element | Valeur |
|---|---|
| Jeu | DermaMNIST (HAM10000, dermoscopie) |
| Classes | 7 (voir `src/data.py::DERMA_CLASSES`) |
| Decoupage | officiel train / val / test |
| Resolution | 64x64 (puis 128x128 si le temps GPU le permet) |
| Licence | CC BY 4.0 (MedMNIST) ; images sources HAM10000 : CC BY-NC 4.0 |
| Classe rare | calculee automatiquement (classe la moins frequente du train) |
