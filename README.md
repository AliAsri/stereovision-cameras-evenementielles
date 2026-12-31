# Stéréovision par caméras événementielles

Détection rapide d'objets en mouvement avec deux caméras événementielles, avec leur distance et leur vitesse.

![Séquence de jour : objet détecté, distance et vitesse](media/chaine_jour_vitesse.webp)

*Extrait favorable d'une séquence de jour (`zurich_city_05_b`, absente de l'apprentissage), ralenti 5 fois. En haut, les étapes du
calcul. En bas, le résultat. La boîte devient rouge quand l'objet approche vite.*

## Contexte

Une caméra classique à 20 images par seconde ne voit rien entre deux images, soit pendant 50 ms. À 50 km/h, une voiture parcourt
environ 70 cm dans ce temps.

Dans une caméra événementielle, chaque pixel envoie un signal dès que sa luminosité change : l'information arrive en continu. Mais
quand notre voiture roule, le décor envoie lui aussi des événements. Il faut donc trouver ce qui bouge vraiment.

![Même scène vue par une caméra classique et par une caméra événementielle](media/cameras.webp)

*La même scène, ralentie 4 fois : caméra classique à gauche, événements à droite.*

## Objectif

Réagir le plus vite possible à un objet qui bouge, sur le processeur d'un ordinateur portable et sans carte graphique. Pour chaque
objet, le programme donne sa position, sa distance, sa vitesse réelle et une alerte s'il approche vite.

## Données

Le projet utilise [DSEC](https://dsec.ifi.uzh.ch/), un jeu de séquences de conduite filmées en Suisse avec deux caméras
événementielles et un LiDAR. Les objets mobiles sont annotés dans DSEC-MOS et DSEC-MOTS. Les masques de `09_c` ont été faits pour ce
projet, avec SAM 2.1 et un choix des objets à la main.

| Partie | Séquences |
|---|---|
| Apprentissage | 19 séquences : 17 de `zurich_city`, dont le début de `09_b` (70 %), `interlaken_00_c` et `thun_00_a` |
| Validation | `04_e` et la fin de `09_b` (25 %) |
| Test | `13_a` (jour), `09_e` (nuit), `13_b` (jour) |

## Méthode

Une étape est prévue toutes les 12,5 ms et ne lit que les événements arrivés depuis la précédente. Si un calcul dure plus longtemps,
l'étape suivante est retardée ; les temps de réaction plus bas en tiennent compte.

1. **Détection.** Un petit U-Net (489 729 paramètres, INT8, OpenVINO) lit les 50 dernières millisecondes des deux caméras, et la vue
   gauche d'il y a 100 ms. Il donne pour chaque pixel la probabilité qu'il appartienne à un objet mobile.
2. **Regroupement.** Les pixels retenus (probabilité d'au moins 0,15) sont réunis en objets. Un objet doit avoir au moins 40 pixels
   et un pic de probabilité de 0,9.
3. **Distance.** StereoBM (OpenCV) compare les deux caméras, seulement dans les bandes de l'image où il y a un objet. Une distance qui
   donnerait une taille impossible, hors de 0,3 à 4,5 m, est refusée s'il reste assez d'autres mesures. La distance affichée est une moyenne sur 100 ms.
4. **Vitesse.** Des points du décor fixe, suivis pendant 100 ms, donnent la vitesse de notre voiture. On y ajoute le déplacement de
   l'objet par rapport à nous pour avoir sa vitesse par rapport au sol. Il n'y a ni GPS ni autre capteur.
5. **Alerte d'approche.** Elle s'allume si l'objet est à moins de 30 m et arrive à notre hauteur en moins de 4 s. Il peut passer à
   côté : ce n'est pas une prévision de choc.

La version rapide est dans `fast.py`. `learned.py` contient la même chaîne écrite étape par étape, pour vérifier : les deux donnent
exactement les mêmes objets.

## Résultats

Mesures sur un AMD Ryzen 5 PRO 7535U (6 cœurs). Les fichiers de résultats, avec les intervalles de
confiance (blocs d'une seconde), sont dans `outputs/`, sauf ceux de l'alerte d'approche. Les totaux réunissent les fichiers de `13_b` et
ceux des deux autres séquences.

**Détection**

| | Précision | Rappel | F1 |
|---|---|---|---|
| `13_a` (jour) | 83,2 % | 61,6 % | 70,8 % |
| `09_e` (nuit) | 77,5 % | 71,7 % | 74,5 % |
| `13_b` (jour) | 73,4 % | 69,7 % | 71,5 % |
| **Tout le test** | **78,4 %** | **68,8 %** | **73,3 %** |

Un objet compte s'il a au moins 50 pixels actifs, et une détection peut couvrir plusieurs objets voisins. Si on l'associe à un seul, le
F1 total est de 68,3 %.

**Temps de réaction**

C'est l'attente de la prochaine étape, ou de la prochaine image, plus le calcul. YOLO26n lit les images d'une caméra classique. Les
cadences de 30 et 60 images par seconde sont simulées, car DSEC est filmé à 20.

| | Calcul | 20 i/s | 30 i/s | 60 i/s |
|---|---|---|---|---|
| **Notre chaîne, stéréo comprise** | **11,9 ms** | **21,0 ms** | **21,0 ms** | **21,0 ms** |
| YOLO26n (INT8) | 13,5 ms | 38,4 ms | 30,1 ms | 22,9 ms |

L'écart est net à 20 et 30 images par seconde. À 60, il tombe à 2 ms en moyenne et disparaît de nuit. YOLO26n place aussi mieux ses
boîtes (F1 de 52,0 % contre 45,3 % avec une IoU de 0,5).

Ces temps datent d'avant l'ajout de la vitesse, qui coûte environ 0,1 ms de calcul et 0,3 ms de réaction.

**Distance et vitesse**

Erreurs médianes, comparées au LiDAR. La distance est celle de chaque étape, avant la moyenne sur 100 ms :

| | Séquences | Erreur |
|---|---|---|
| Distance, nuit | `09_e` (test) | 8,8 % |
| Distance, nuit | `09_b` (validation) | 11,5 % |
| Distance, jour | `04_e` (validation) | 4,0 % |
| Vitesse de notre voiture | `04_e` et `09_b` | 1,1 km/h |
| Vitesse des objets à moins de 30 m | `04_e` et `09_b` | 6,3 km/h (14 objets) |

DSEC ne donne pas la distance LiDAR pour `13_a` et `13_b`. Une partie de `09_b` a servi à l'apprentissage du réseau. Pour la vitesse
des objets, une mesure sur quatre s'écarte de plus de 15 km/h, et il faut suivre l'objet 400 ms avant d'en avoir une.

**Alerte d'approche** : sur `09_e`, elle est active à 11 des 17 instants d'approche, et 11 alertes sur 14 sont justes.

La règle de taille, le suivi des distances et l'alerte ont été ajoutés après une première mesure du test. Ils ont été réglés sans
lui et ne changent aucune détection.

## Installation

Python 3.12, sous Windows :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Les données se placent dans `~/data/evstereo`, ou dans le dossier donné par la variable `EVSTEREO_DATA` :

```
<séquence>/events/{left,right}/events.h5, rectify_map.h5
<séquence>/calibration/cam_to_cam.yaml
<séquence>/images/timestamps.txt
<séquence>/disparity/event/*.png            distances LiDAR, si elles existent
<séquence>/disparity/timestamps.txt         leurs instants
dsec_mos/DSEC-MOS/gt_mask/<séquence>/*.png  masques des objets mobiles
rgb/<séquence>/*.png                        images couleur, pour la comparaison avec YOLO
models/                                     réseaux appris
```

## Utilisation

Les réseaux appris et les masques ne sont pas dans ce dépôt. Il faut donc refaire l'apprentissage, et les chiffres obtenus peuvent
différer. Le réseau mesuré ici a été appris sur GPU, avec les 19 séquences et 18 époques ; la commande ci-dessous suit la même
recette sur processeur, avec 12 séquences et 6 époques. L'étalonnage INT8 se fait aussi sur ces 12 séquences.

```powershell
$py = ".venv\Scripts\python.exe"

# préparer les données et apprendre
$seqs = "04_b 04_c 04_d 04_e 04_f 00_a 00_b 01_c 01_d 01_e 14_b 14_c 09_b".Split() | ForEach-Object { "zurich_city_$_" }
& $py scripts\build_mos_dataset.py $seqs --offset 0 --aligne
& $py scripts\build_mos_dataset.py $seqs --offset 1 --aligne
& $py scripts\train_mos_unet.py --aligne --seed 3 --tag FINAL_s3
& $py scripts\quantize_int8.py

# mesurer
& $py scripts\evaluate.py --split test --out runs\test.json            # détection (13_b : --split nouveau)
& $py scripts\eval_depth_gt.py --out runs\profondeur.json              # distance
& $py scripts\eval_speed.py --out runs\vitesse.json                    # vitesse
& $py scripts\bench_reaction.py --split test --out runs\reaction.json  # temps, face à YOLO
```

Pour la comparaison, exporter d'abord YOLO26n avec `yolo export model=yolo26n.pt format=openvino imgsz=480,640`, le passer en INT8 avec
NNCF (images hors du test), puis le mettre dans `models/yolo26n_480x640_int8_openvino_model`.

## Organisation

```
src/evstereo/
  io_dsec.py      lecture de DSEC et rectification
  fast.py         chaîne rapide, celle qui est mesurée
  learned.py      U-Net, réglages et chaîne de référence
  stereo.py       surfaces temporelles et StereoBM
  detection.py    objets, distance, vitesse et alerte
  egomotion.py    mouvement de notre voiture
  evaluation.py   métriques
scripts/          données, apprentissage et mesures
outputs/          résultats en JSON et protocoles
```

## Références et licence

- DSEC : Gehrig et al., *IEEE RA-L*, 2021.
- DSEC-MOS : Zhou et al., 2024.
- DSEC-MOTS : Georgoulis et al., *3DV*, 2024 ([article](https://arxiv.org/abs/2403.04562)). Accès sur demande auprès des auteurs.

Le code est sous licence MIT. Les animations de `media/` viennent de DSEC. Elles ont été recadrées, ralenties et annotées, et sont
sous [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Les jeux de données et les bibliothèques gardent leurs licences ;
ultralytics, utilisé seulement pour la comparaison, est sous AGPL-3.0.
