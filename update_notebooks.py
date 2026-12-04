"""
Script pour mettre a jour et executer tous les notebooks de medsynth.
"""
import os
import sys
import glob
import time
import nbformat
from nbclient import NotebookClient

ROOT = os.path.abspath("medsynth")
NOTEBOOKS_DIR = os.path.join(ROOT, "notebooks")

print(f"Racine projet: {ROOT}")
print(f"Dossier notebooks: {NOTEBOOKS_DIR}")

# -------------------------------------------------------------
# 1. Definitions des cellules pour chaque notebook
# -------------------------------------------------------------

ENV_CELL = (
    "# --- Configuration environnement et chemins ---\n"
    "import os, sys, torch\n"
    "\n"
    "# Ajouter automatiquement la racine du projet (medsynth) au sys.path et s'y positionner\n"
    "notebook_dir = os.path.abspath(os.path.dirname('__file__') if '__file__' in locals() else os.getcwd())\n"
    "project_root = os.path.abspath(os.path.join(notebook_dir, '..')) if os.path.basename(notebook_dir) == 'notebooks' else os.path.abspath(notebook_dir)\n"
    "if project_root not in sys.path:\n"
    "    sys.path.insert(0, project_root)\n"
    "os.chdir(project_root)\n"
    "\n"
    "os.makedirs('results', exist_ok=True)\n"
    "os.makedirs('outputs', exist_ok=True)\n"
    "\n"
    "print('Repertoire actif :', os.getcwd())\n"
    "print('Device :', 'GPU' if torch.cuda.is_available() else 'CPU')\n"
    "FAKE = ''   # mettre '--fake' pour tester sans telecharger\n"
)

SAFEGUARD = (
    "import os, sys\n"
    "for _p in [os.path.abspath('..'), os.path.abspath('.')]:\n"
    "    if os.path.isdir(os.path.join(_p, 'src')) and _p not in sys.path:\n"
    "        sys.path.insert(0, _p); os.chdir(_p)\n"
)

NOTEBOOK_CONTENTS = {
    "01_data.ipynb": [
        ("markdown", "# 01 - Donnees : DermaMNIST\nObjectif : charger les donnees, visualiser le desequilibre des classes, identifier la classe rare."),
        ("code", ENV_CELL),
        ("code", 
            SAFEGUARD + "\n"
            "import matplotlib.pyplot as plt, torch\n"
            "from src.data import load_split, rare_class, DERMA_CLASSES\n"
            "from src.utils import save_grid\n"
            "\n"
            "X, y = load_split('train', size=64)\n"
            "Xv, yv = load_split('val', size=64); Xt, yt = load_split('test', size=64)\n"
            "rc, counts = rare_class(y)\n"
            "print('train/val/test :', len(X), len(Xv), len(Xt))\n"
            "print('classe rare :', rc, DERMA_CLASSES[rc])\n"
            "plt.figure(figsize=(7, 3))\n"
            "plt.bar(DERMA_CLASSES, counts)\n"
            "plt.xticks(rotation=60, ha='right')\n"
            "plt.ylabel('images (train)')\n"
            "plt.tight_layout()\n"
            "plt.savefig('results/class_distribution.png', dpi=150)\n"
            "plt.show()\n"
        ),
        ("code",
            SAFEGUARD + "\n"
            "import torch\n"
            "from src.utils import save_grid\n"
            "from IPython.display import Image, display\n"
            "\n"
            "g = torch.cat([X[y == c][:8] for c in range(7)])\n"
            "save_grid(g, 'results/real_samples.png', nrow=8, title='Images REELLES - une ligne par classe')\n"
            "display(Image('results/real_samples.png'))\n"
        )
    ],
    "02_baseline.ipynb": [
        ("markdown", "# 02 - Baseline : classifieur sur donnees reelles\nPoint de reference : F1 macro et **rappel de la classe rare** sans images synthetiques."),
        ("code", ENV_CELL),
        ("code",
            SAFEGUARD + "\n"
            "import json, torch\n"
            "from src.classifier import evaluate, train_classifier\n"
            "from src.data import DERMA_CLASSES, load_split, rare_class, subsample\n"
            "from src.utils import get_device, set_seed\n"
            "\n"
            "dev = get_device()\n"
            "X, y = load_split('train', 64)\n"
            "Xv, yv = load_split('val', 64)\n"
            "Xt, yt = load_split('test', 64)\n"
            "rc, counts = rare_class(y)\n"
            "\n"
            "# ASTUCE VITESSE : Limiter pour une verification fluide sur CPU\n"
            "X, y = subsample(X, y, max_n=400, seed=0, keep_class=rc)\n"
            "Xv, yv = Xv[:150], yv[:150]\n"
            "Xt, yt = Xt[:200], yt[:200]\n"
            "\n"
            "set_seed(0)\n"
            "\n"
            "# Entrainement rapide : 1 epoch suffit pour verifier le fonctionnement sur CPU (~10s)\n"
            "m = train_classifier(X, y, Xv, yv, dev, 7, rc, epochs=1, batch_size=64)\n"
            "\n"
            "# Evaluation sur le jeu de test reel\n"
            "res = evaluate(m, Xt, yt, dev, rc, 7)\n"
            "print('Resultats baseline (seed 0) :')\n"
            "print(json.dumps(res, indent=2))\n"
            "\n"
            "os.makedirs('results', exist_ok=True)\n"
            "json.dump(res, open('results/baseline_seed0.json', 'w'), indent=2)\n"
        ),
        ("markdown", "Les 3 graines sont lancees automatiquement dans le notebook 05. Ici : verification que le pipeline tourne.")
    ],
    "03_cvae.ipynb": [
        ("markdown", "# 03 - CVAE\nEntrainement du VAE conditionnel (config : `configs/cvae.yaml`). Duree indicative : ~20 secondes sur CPU avec 2 epochs."),
        ("code", ENV_CELL),
        ("code", "!{sys.executable} -m src.train_gen --model cvae --config configs/cvae.yaml --epochs 2 $FAKE"),
        ("code",
            SAFEGUARD + "\n"
            "import glob\n"
            "from IPython.display import Image, display\n"
            "\n"
            "sample_files = sorted(glob.glob('outputs/cvae/cvae_samples_ep*.png'))\n"
            "if sample_files:\n"
            "    display(Image(sample_files[-1]))\n"
            "else:\n"
            "    print('Aucun echantillon CVAE trouve.')\n"
        ),
        ("markdown", "**A faire** : tester `beta` (0.1, 0.5, 1.0) et `z_dim` ; noter l'effet sur la nettete et la diversite.")
    ],
    "04_cgan.ipynb": [
        ("markdown", "# 04 - GAN conditionnel\nGenerateur conditionnel + discriminateur a projection, perte hinge, spectral norm (`configs/cgan.yaml`). Duree : ~1 minute sur CPU."),
        ("code", ENV_CELL),
        ("code", "!{sys.executable} -m src.train_gen --model cgan --config configs/cgan.yaml $FAKE"),
        ("code",
            SAFEGUARD + "\n"
            "import glob, pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import Image, display\n"
            "\n"
            "log_path = 'outputs/cgan/cgan_log.csv'\n"
            "if os.path.exists(log_path):\n"
            "    log = pd.read_csv(log_path)\n"
            "    log.plot(x='epoch', y=['d_loss', 'g_loss'], title='Pertes Discriminant / Generateur')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "\n"
            "sample_files = sorted(glob.glob('outputs/cgan/cgan_samples_ep*.png'))\n"
            "if sample_files:\n"
            "    display(Image(sample_files[-1]))\n"
            "else:\n"
            "    print('Aucun echantillon cGAN trouve.')\n"
        ),
        ("markdown", "**A faire** : surveiller le mode collapse (images toutes identiques) ; comparer plusieurs `epochs` et `lr`.")
    ],
    "05_eval_tstr.ipynb": [
        ("markdown", "# 05 - Evaluation : qualite et utilite\n1. Qualite et non-memorisation. 2. Classe rare + synthetique. 3. TSTR (Train on Synthetic, Test on Real)."),
        ("code", ENV_CELL),
        ("code", "# Generation des grilles et metriques de non-memorisation (KID + L2)\n!{sys.executable} -m src.run_eval_gen --config configs/utility.yaml --skip_fid $FAKE"),
        ("code", "# Evaluation de l'utilite clinique (baseline vs CVAE vs cGAN et TSTR)\n!{sys.executable} -m src.run_utility --config configs/utility.yaml --quick $FAKE"),
        ("code",
            SAFEGUARD + "\n"
            "import os, pandas as pd\n"
            "from IPython.display import Image, display\n"
            "\n"
            "summary_path = 'results/utility_summary.csv'\n"
            "if os.path.exists(summary_path):\n"
            "    display(pd.read_csv(summary_path, header=[0, 1], index_col=[0, 1, 2]))\n"
            "\n"
            "for img_p in ['results/rare_recall_vs_synthetic.png', 'results/comparison_real_cvae_cgan.png']:\n"
            "    if os.path.exists(img_p):\n"
            "        display(Image(img_p))\n"
        )
    ],
    "06_memorization.ipynb": [
        ("markdown", "# 06 - Le modele recopie-t-il l'entrainement ?\nChaque colonne : image generee (haut) et son plus proche voisin dans l'entrainement (bas). Attention : une image **floue** est naturellement proche de beaucoup d'images ; juger aussi visuellement."),
        ("code", ENV_CELL),
        ("code",
            SAFEGUARD + "\n"
            "import os, json\n"
            "from IPython.display import Image, display\n"
            "\n"
            "eval_path = 'results/generation_eval.json'\n"
            "if os.path.exists(eval_path):\n"
            "    with open(eval_path, 'r', encoding='utf-8') as f:\n"
            "        print(json.dumps(json.load(f), indent=2))\n"
            "\n"
            "for n in ['cvae', 'cgan']:\n"
            "    print(f'=== Plus proches voisins pour {n.upper()} ===')\n"
            "    for prefix in ['memorization_', 'memorization_rare_']:\n"
            "        p = f'results/{prefix}{n}.png'\n"
            "        if os.path.exists(p):\n"
            "            display(Image(p))\n"
        )
    ],
    "07_demo.ipynb": [
        ("markdown", "# 07 - Demo interactive\nDemonstration interactive Gradio permettant de generer des images selon la classe choisie et de les marquer."),
        ("code", ENV_CELL),
        ("code",
            SAFEGUARD + "\n"
            "# Lancement de l'application interactive Gradio\n"
            "# prevent_thread_lock=True permet d'activer le serveur web sans bloquer l'execution du notebook\n"
            "from demo.app import demo\n"
            "\n"
            "app, local_url, share_url = demo.launch(prevent_thread_lock=True, share=False)\n"
            "print('=' * 60)\n"
            "print(f'Application Gradio activee avec succes !')\n"
            "print(f'Lien local : {local_url}')\n"
            "print('=' * 60)\n"
        ),
        ("markdown", "**Note pour terminal autonome** :\nPour lancer l'application en serveur continu dans un terminal standard, executez :\n```bash\npython demo/app.py\n```")
    ]
}

# -------------------------------------------------------------
# 2. Ecriture des notebooks
# -------------------------------------------------------------
for filename, cells in NOTEBOOK_CONTENTS.items():
    nb_path = os.path.join(NOTEBOOKS_DIR, filename)
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python (medsynth)",
            "language": "python",
            "name": "medsynth"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    }
    for cell_type, source in cells:
        if cell_type == "markdown":
            nb.cells.append(nbformat.v4.new_markdown_cell(source))
        elif cell_type == "code":
            nb.cells.append(nbformat.v4.new_code_cell(source))
            
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"[OK] Notebook reecrit : {filename}")

print("\nTous les notebooks ont ete reecrits avec succes.")
