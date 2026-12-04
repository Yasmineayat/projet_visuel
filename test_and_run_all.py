"""
Execute all notebooks in medsynth/notebooks sequentially and verify zero errors.
"""
import os
import sys
import time
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

NOTEBOOKS = [
    "01_data.ipynb",
    "02_baseline.ipynb",
    "03_cvae.ipynb",
    "04_cgan.ipynb",
    "05_eval_tstr.ipynb",
    "06_memorization.ipynb",
    "07_demo.ipynb"
]

NOTEBOOKS_DIR = os.path.abspath("medsynth/notebooks")
PROJECT_ROOT = os.path.abspath("medsynth")

print(f"Lancement de la suite de tests des 7 notebooks...", flush=True)
print(f"Repertoire : {NOTEBOOKS_DIR}\n", flush=True)

results = {}

for nb_name in NOTEBOOKS:
    nb_path = os.path.join(NOTEBOOKS_DIR, nb_name)
    print("=" * 60, flush=True)
    print(f"Execution du notebook : {nb_name} ...", flush=True)
    start_t = time.time()
    
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
        
    ep = ExecutePreprocessor(timeout=600, kernel_name="medsynth")
    
    try:
        ep.preprocess(nb, {"metadata": {"path": NOTEBOOKS_DIR}})
        elapsed = time.time() - start_t
        print(f"[REUSSI] {nb_name} termine en {elapsed:.1f} secondes sans aucune erreur.", flush=True)
        results[nb_name] = ("OK", elapsed, None)
        
        # Sauvegarder le notebook avec ses sorties executees
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
            
    except Exception as e:
        elapsed = time.time() - start_t
        print(f"[ERREUR] {nb_name} a echoue apres {elapsed:.1f}s :", flush=True)
        print(f"Exception: {e}", flush=True)
        results[nb_name] = ("ERROR", elapsed, str(e))
        # Sauvegarder meme en cas d'erreur partielle pour inspection
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        # S'arreter pour diagnostiquer l'erreur
        break

print("\n" + "=" * 60)
print("RECAPITULATIF DE L'EXECUTION DES NOTEBOOKS :")
print("=" * 60)
all_ok = True
for name, (status, el, err) in results.items():
    if status == "OK":
        print(f"  - {name:25s} : [VALIDE] ({el:.1f}s)")
    else:
        print(f"  - {name:25s} : [ECHEC] ({el:.1f}s) -> {err}")
        all_ok = False

if all_ok and len(results) == len(NOTEBOOKS):
    print("\nSUCCES : Les 7 notebooks se sont executes avec succes sans aucune erreur !")
else:
    print(f"\nATTENTION : Certains notebooks n'ont pas encore ete executes ou ont echoue.")
