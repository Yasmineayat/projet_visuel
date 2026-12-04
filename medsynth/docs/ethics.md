# Reflexion ethique

1. **Usage** : les images generees sont synthetiques et experimentales. Elles ne sont pas des preuves
   cliniques et ne doivent jamais servir a un diagnostic. Chaque image de la demo est marquee "SYNTHETIQUE".
2. **Vie privee** : un modele generatif peut memoriser et reproduire des images d'entrainement.
   Nous mesurons ce risque (distance au plus proche voisin, voir `results/memorization_*.png`).
3. **Biais** : DermaMNIST provient de HAM10000 (patients et types de peau peu diversifies).
   Les modeles reproduisent et peuvent amplifier ces biais ; resultats non generalisables a toutes les peaux.
4. **Desequilibre** : les classes rares ont peu d'images ; une amelioration moyenne peut masquer
   une degradation sur d'autres classes. Nous rapportons F1 macro et rappel par classe.
5. **Licence des donnees** : MedMNIST+ est distribue sous CC BY 4.0 ; HAM10000 sous CC BY-NC 4.0 (usage non commercial).
   Citer Yang et al. (MedMNIST v2) et Tschandl et al. (HAM10000).
6. **Honnetete des resultats** : toutes les experiences sont repetees sur plusieurs graines ;
   on rapporte moyenne et ecart-type, y compris quand le synthetique n'aide pas.
