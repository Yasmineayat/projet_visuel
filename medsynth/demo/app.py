"""Demo : choisir un modele et une classe, generer des images marquees "SYNTHETIQUE".

    python demo/app.py                     (local)
    Sur Colab : lancer avec share=True (par defaut ci-dessous) pour obtenir un lien public.
"""
import os
import sys
import argparse
import torch
import gradio as gr
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.train_gen import load_generator, generate
from src.data import DERMA_CLASSES
from src.utils import to01, get_device

DEV = get_device()
CKPTS = {
    "CVAE": os.path.join(ROOT, "outputs/cvae/cvae.pt"),
    "cGAN": os.path.join(ROOT, "outputs/cgan/cgan.pt")
}
MODELS = {k: load_generator(p, DEV)[0] for k, p in CKPTS.items() if os.path.exists(p)}
assert MODELS, "Aucun checkpoint trouve : entrainez d'abord un modele dans outputs/."


def to_pil(x, scale=4):
    arr = (to01(x).permute(1, 2, 0).numpy() * 255).astype("uint8")
    img = Image.fromarray(arr).resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.BICUBIC)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 20], fill=(0, 0, 0))
    d.text((8, 4), "SYNTHETIQUE - non clinique", fill=(255, 80, 80))
    return img


def run_generation(model_name, cls_name, n, seed):
    torch.manual_seed(int(seed))
    y = torch.full((int(n),), DERMA_CLASSES.index(cls_name), dtype=torch.long)
    imgs = generate(MODELS[model_name], y, DEV)
    return [to_pil(i) for i in imgs]


with gr.Blocks(title="Images dermoscopiques synthetiques (DermaMNIST)") as demo:
    gr.Markdown(
        "# Projet 2 - Generation Controlee d'Images Medicales (DermaMNIST)\n"
        "**Modalite** : Dermoscopie (DermaMNIST MedMNIST+ v2, 64x64)\n\n"
        "> **Avertissement Ethique** : Images **synthetiques** produites par CVAE et cGAN a but purement pedagogique et experimental. "
        "Elles ne proviennent directement d'aucun patient reel et **ne doivent en aucun cas etre utilisees a des fins de diagnostic clinique**."
    )
    with gr.Row():
        with gr.Column(scale=1):
            m = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="1. Modele Generatif")
            c = gr.Dropdown(
                DERMA_CLASSES,
                value="dermatofibroma",
                label="2. Classe de lesion (dermatofibroma = classe rare)"
            )
            n = gr.Slider(1, 8, value=4, step=1, label="3. Nombre d'images a generer")
            s = gr.Number(value=42, label="4. Graine aleatoire (Seed)")
            btn = gr.Button("Generer les images", variant="primary")
        with gr.Column(scale=2):
            gallery = gr.Gallery(label="Images synthetiques generees (marquees)", columns=4, height="auto")

    btn.click(run_generation, inputs=[m, c, n, s], outputs=gallery)

    gr.Markdown("---")
    gr.Markdown(
        "### Verification de conformite & Ethique\n"
        "- **Conditionnement de classe** : generation ciblee selon le type histologique choisi.\n"
        "- **Non-memorisation** : cGAN presente 0.0% de copies de l'entrainement (mediane L2 = 0.189 > reference test = 0.138).\n"
        "- **Classe rare** : dermatofibrome (80 exemples dans le jeu reel train) utilise pour l'evaluation de l'utilite de classification."
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Creer un lien public Gradio")
    parser.add_argument("--port", type=int, default=7860, help="Port d'ecoute local")
    args = parser.parse_args()
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)
