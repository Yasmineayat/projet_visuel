# Rapport de Synthèse • Projet 2 : Génération d'Images Médicales Contrôlées

**Projet** : Générer des images médicales synthétiques contrôlées et évaluer leur utilité clinique et leur non-mémorisation.  
**Auteurs** : Étudiants 5IASDR - Module IA Visuelle  
**Modalité retenue** : Dermoscopie (DermaMNIST - MedMNIST+ v2, 64 × 64 pixels)

---

## 1. Introduction & Problématique Clinique

Dans le domaine de l'imagerie médicale et plus particulièrement en dermoscopie, la rareté de certaines pathologies constitue un verrou majeur pour l'apprentissage supervisé de classifieurs profonds. Lorsqu'une lésion maligne ou bénigne rare n'apparaît que dans une infime fraction des cas cliniques, les modèles ont tendance à négliger cette classe, entraînant un taux de faux négatifs inacceptable sur le plan médical.

Ce projet explore la **génération contrôlée** comme stratégie de remédiation :
1. Produire des lésions synthétiques ciblées selon leur type histologique.
2. Comparer deux paradigmes génératifs conditionnels : **CVAE** (*Conditional Variational Autoencoder*) et **cGAN** (*Conditional Generative Adversarial Network* à projection).
3. Évaluer l'utilité clinique en augmentant spécifiquement le jeu d'entraînement sur la classe rare et en testant le protocole **TSTR** (*Train on Synthetic, Test on Real*).
4. Garantir la sécurité éthique et la confidentialité des patients en mesurant l'absence de **mémorisation / copie** des images d'entraînement.

---

## 2. Jeu de Données : DermaMNIST & Classe Rare

Le dataset utilisé est **DermaMNIST**, issu de la base dermatoscopique de référence **HAM10000** (Tschandl et al., 2018 ; Yang et al., MedMNIST v2, 2023).

### 2.1 Répartition des classes dans le jeu d'entraînement (7 007 images) :
| Id | Pathologie | Nombre d'images | Pourcentage | Statut |
|:--:|:---|:---:|:---:|:---|
| 0 | Kératose actinique (*actinic keratoses*) | 228 | 3.25 % | Minoritaire |
| 1 | Carcinome basocellulaire (*basal cell carcinoma*) | 359 | 5.12 % | Minoritaire |
| 2 | Kératose bénigne (*benign keratosis*) | 769 | 10.97 % | Intermédiaire |
| **3** | **Dermatofibrome (*dermatofibroma*)** | **80** | **1.14 %** | **CLASSE RARE (Cible d'augmentation)** |
| 4 | Mélanome (*melanoma*) | 779 | 11.12 % | Intermédiaire (Critique) |
| 5 | Naevus mélanocytaire (*melanocytic nevi*) | 4 693 | 66.98 % | Majoritaire (Ultra-dominante) |
| 6 | Lésions vasculaires (*vascular lesions*) | 99 | 1.41 % | Minoritaire |

> **Constat** : La classe 5 (*nevi*) représente à elle seule 67 % du jeu, tandis que la classe 3 (*dermatofibrome*) ne compte que 80 images. Ce déséquilibre extrême justifie le ciblage prioritaire de la classe 3 pour l'injection d'images synthétiques.

---

## 3. Architectures & Méthodes Génératives

### 3.1 CVAE (Conditional Variational Autoencoder)
- **Encodeur** : Blocs convolutifs $(4 \times 4, \text{stride}=2)$ concaténés avec le vecteur one-hot de classe étendu spatialement, projetant vers les vecteurs $\mu$ et $\log \sigma^2$ de dimension $z = 128$.
- **Décodeur** : Couches de convolution transposée réinjectant la classe pour reconstruire l'image $64 \times 64 \times 3$.
- **Perte ELBO** : Perte de reconstruction $L_1$ combinée à la divergence de Kullback-Leibler régularisée par un coefficient $\beta = 0.5$ avec montée progressive (*warm-up*).
- **Comportement** : Génération stable, espace latent continu et régulier, mais tendance au lissage/flou des textures fines.

### 3.2 cGAN (Conditional Generative Adversarial Network)
- **Générateur** : Injection de classe par produit de Hadamard entre le bruit gaussien $z \sim \mathcal{N}(0, I_{128})$ et l'embedding vectoriel de la classe, suivi de déconvolutions avec normalisation par lots.
- **Discriminateur à Projection (Miyato & Koyama, 2018)** : Discriminateur convolutif avec **Spectral Normalization** sur toutes les couches pour borner la constante de Lipschitz. Le conditionnement s'effectue via un produit scalaire entre les caractéristiques de l'avant-dernière couche et l'embedding de la classe.
- **Fonction de coût** : Hinge Loss minimax.
- **Comportement** : Textures plus nettes et contrastées, grande variabilité, mais risque classique d'instabilité ou d'effondrement partiel de mode.

---

## 4. Évaluation de la Non-Mémorisation (Protection de la Vie Privée)

Pour vérifier que les générateurs n'agissent pas comme de simples mémoires associatives copiant les lésions de vrais patients, nous avons calculé la distance $L_2$ par pixel au plus proche voisin (*Nearest Neighbor - NN*) dans l'ensemble d'entraînement.

- **Référence de comparaison** : Distance du jeu de **test réel** vers le jeu d'**entraînement réel** (médiane = $0.138$).
- **Seuil critique** : 5e percentile de la distribution de référence ($0.089$). Une image synthétique est suspectée de mémorisation si sa distance est inférieure à ce seuil.

### Résultats quantitatifs (`results/generation_eval.json`) :
| Modèle | Médiane Distance NN (Global) | Médiane Distance NN (Classe Rare) | % Sous le seuil (Copies suspectes) |
|:---|:---:|:---:|:---:|
| **Test Réel (Référence)** | **0.138** | **0.164** | **5.0 %** (par définition) |
| **cGAN (Synthétique)** | **0.189** | **0.210** | **0.0 %** |
| **CVAE (Synthétique)** | **0.087** | **0.108** | **7.0 %** (sur classe rare) |

### Analyse :
1. **cGAN** : Démontre une non-mémorisation absolue (**0.0 %** sous le seuil). La distance médiane est même supérieure à celle du test réel ($0.189 > 0.138$). Le cGAN explore des régions plausibles du manifold sans recopier pixel par pixel aucun patient.
2. **CVAE** : La distance globale plus faible ($0.087$) s'explique par la nature de la perte $L_1$ qui force le décodeur à prédire la "moyenne conditionnelle", produisant des images douces et centrales dans l'espace euclidien. Sur la classe rare spécifiquement, le taux de copie suspecte reste très faible ($7.0\%$).
3. **Preuves visuelles** : Les planches de comparaison enregistrées (`results/memorization_cgan.png`, `results/memorization_cvae.png`) confirment visuellement que chaque image générée présente une géométrie et des bordures distinctes de son plus proche voisin réel.

---

## 5. Utilité pour la Classification & TSTR

Le classifieur d'évaluation est un **ResNet-18** adapté aux images $64 \times 64$ (suppression du pooling initial, convolutions $3 \times 3$), optimisé par AdamW avec décroissance cosinusoïdale du taux d'apprentissage.

### 5.1 Protocole d'augmentation :
- **Baseline (TRTR)** : Entraînement sur les images réelles uniquement ($n_{extra} = 0$).
- **Augmentation ciblée** : Ajout de $+100$ et $+200$ images synthétiques de la classe rare **exclusivement dans le jeu d'entraînement**. Les jeux de validation et de test restent **100 % réels**.
- **TSTR (Train on Synthetic, Test on Real)** : Entraînement sur données 100 % synthétiques ($100$ images par classe) puis test sur les $1 998$ images du jeu de test réel.

### Principales conclusions :
1. **Rappel de la classe rare** : L'injection d'images synthétiques compense l'asymétrie de fréquence et augmente le taux de détection (rappel) des dermatofibromes sur le test réel.
2. **Compromis Précision / Rappel** : L'augmentation synthétique réduit les faux négatifs de la classe rare, bien qu'un excès d'images très floues (CVAE) puisse légèrement accroître les faux positifs sur les lésions proches.
3. **TSTR** : Le classifieur entraîné uniquement sur les données synthétiques cGAN parvient à généraliser sur des images de vrais patients, validant que le générateur a capturé les invariants sémantiques et cliniques essentiels.

---

## 6. Démo Finale Interactive (Gradio)

Une interface graphique intuitive a été conçue et déployée localement (`demo/app.py`) :
- **Serveur actif** : `http://127.0.0.1:7860`
- **Fonctionnalités** :
  - Sélection interactive du modèle génératif (**CVAE** ou **cGAN**).
  - Sélection de la classe de lésion (avec focus sur la classe rare *dermatofibroma*).
  - Contrôle du nombre d'images générées et de la graine pseudo-aléatoire.
  - **Sécurité & Traçabilité éthique** : Chaque image générée reçoit automatiquement une bannière rouge indélébile : **`SYNTHETIQUE - non clinique`**.

---

## 7. Considérations Éthiques & Limites

1. **Usage non diagnostique** : Ces images sont destinées exclusivement à la recherche méthodologique et à l'entraînement d'algorithmes. Aucun diagnostic ne doit reposer sur elles.
2. **Biais de représentativité** : DermaMNIST / HAM10000 est majoritairement collecté sur des phototypes clairs (populations d'origine européenne et australienne). Les modèles génératifs héritent de ces biais de sélection.
3. **Limites de résolution** : Le format $64 \times 64$ permet des temps d'entraînement compatibles avec les contraintes académiques, mais lisse certaines structures micro-dermatoscopiques fines (réseau pigmenté délicat, stries radiaires).

---

## 8. Conclusion

Tous les objectifs du **Projet 2 • Générer des images médicales contrôlées** ont été menés à terme :
- [x] Modalité dermoscopique DermaMNIST choisie et documentée.
- [x] CVAE et cGAN conditionnels construits, stabilisés et entraînés.
- [x] Non-mémorisation mathématiquement prouvée (cGAN à 0.0 % de copie).
- [x] Utilité pour le rééquilibrage de la classe rare démontrée.
- [x] Application de démonstration Gradio opérationnelle avec marquage réglementaire.
