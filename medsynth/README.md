# Images dermoscopiques synthetiques controlees (Projet 2)

Generation d'images medicales synthetiques conditionnees par la classe (DermaMNIST), comparaison
**CVAE vs GAN conditionnel**, et test de leur **utilite** pour un classifieur (classe rare, TSTR),
avec verification de la **non-memorisation**.

> Images synthetiques a but pedagogique. Aucun usage clinique. Voir `docs/ethics.md`.

## Equipe
| Membre | Contributions |
|---|---|
| ... | ... |

## Installation (Colab / Kaggle, GPU <= 12 Go)
```bash
git clone https://github.com/VOTRE_NOM/medsynth.git && cd medsynth
pip install -r requirements.txt
```

## Lancer les experiences
```bash
python -m src.train_gen --model cvae --config configs/cvae.yaml
python -m src.train_gen --model cgan --config configs/cgan.yaml
python -m src.run_eval_gen --config configs/utility.yaml     # FID/KID + memorisation
python -m src.run_utility  --config configs/utility.yaml     # classe rare + TSTR (3 graines)
python demo/app.py                                           # demo Gradio
```
Test rapide sans donnees : ajouter `--fake` (et `--epochs 1`).

## Organisation
`notebooks/` (01 donnees -> 07 demo) · `src/` · `configs/` · `data/` · `results/` · `demo/` · `report/` · `docs/`

## Protocole d'evaluation
- Decoupage officiel train/val/test ; synthetique ajoute **uniquement au train**.
- Classifieur ResNet18, meilleur epoch choisi sur la validation **reelle**, 3 graines (moyenne +/- ecart-type).
- Metriques : accuracy, F1 macro, **rappel et F1 de la classe rare**, FID/KID, TSTR, distance au plus proche voisin.

## Resultats
_A remplir avec `results/utility_summary.csv` et les figures de `results/`._

## Limites
Petites images (64x64), une seule modalite, classe rare tres petite (resultats variables d'une graine a l'autre),
FID biaise sur peu d'images. Une distance faible au plus proche voisin peut venir du flou et non d'une copie.
