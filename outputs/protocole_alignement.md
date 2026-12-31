# Réentraînement aligné : protocole (écrit le 22/12/2026, avant tout apprentissage)

« V1 » désigne la version précédente de la chaîne (réseau `unet_mos_2C_12seq`, 16/12/2026). La recette alignée retenue ici est celle
du réseau final (`unet_mos_FINAL_s3`), appris ensuite sur 19 séquences et 18 époques.

**But** : corriger trois défauts de l'apprentissage, sans changer l'architecture ni le temps de calcul.
1. Le masque i est associé à l'image i (mesuré sur 7 séquences) ; la V1 l'associe à la fenêtre qui finit à l'image i + 1.
2. L'âge de la grille passée est tiré au hasard parmi 89, 100 et 111 ms (en boucle réelle il varie ; la V1 n'a appris que 100 ms).
3. Les découpes sont prises dans les seules lignes lues par la chaîne (à partir de `row0`).

Tout le reste est identique à la V1 : 15 canaux, 6 époques, dernière époque gardée, même perte, même pas.

**Comparaison** : 3 graines (0, 1, 2) contre les réseaux `HO_2C_s0..s2` déjà appris avec la recette V1. Mêmes 9 séquences
d'apprentissage. Mesure sur trois séquences de lieux non appris : `09_b` (nuit), `14_b`, `14_c` (jour), masques impairs.
Les deux recettes sont mesurées avec le masque i et la fenêtre finissant à l'image i, pour les trois âges de grille.
Mesure principale : F1 objet du masque, moyen sur les trois séquences et les trois âges. Pour chaque recette, seuil, taille et
pic sont choisis sur la même grille, sur ces séquences. Intervalle à 95 % : tirage des graines et de blocs de 5 s.

**Décision**
- Écart ≥ +1 point et intervalle au-dessus de 0 : gain établi, recette retenue.
- Sinon, borne basse de l'intervalle au-dessus de −2 points : pas de gain annoncé, mais la recette est retenue parce qu'elle
  corrige l'association des masques.
- Sinon : la recette V1 est gardée.
- Aucune autre recette n'est essayée à la suite de ce résultat sans un nouveau protocole.

**Ensuite**, si elle est retenue : apprentissage sur les 12 séquences (graine 0), INT8, réglages choisis sur la validation.
Le test, `13_b` et les séquences DSEC nouvelles ne sont pas utilisés ici.

### Précision (22/12/2026, avant tout apprentissage)
Grille des réglages, la même pour les deux recettes : seuil 0,2 à 0,7 (pas de 0,1), taille 20, 40 ou 100 pixels, pic 0,80 ; 0,85 ;
0,90 ; 0,95 ; 0,98 ; 0,99 ou 0,995. Les pics sous 0,95 sont ajoutés parce que certains réseaux V1 les préfèrent sur ces lieux.

### Compléments (22/12/2026, pendant l'apprentissage de la graine 0, aucun réseau aligné terminé ni évalué)
Suite à une relecture de la méthode, simulée sur les réseaux V1 seulement :
- Blocs de 5 s tirés de façon circulaire (sinon les bords des séquences sont sous-représentés), comme dans l'essai à 5 graines du 17/12.
- Avec 3 graines, un écart nul n'est pas distingué d'une petite perte. Si le cas (a) n'est pas atteint, les graines 3 et 4 sont apprises (elles
  existent déjà pour la V1) et la même règle est appliquée une seule fois, à 5 graines contre 5. Ce second résultat est définitif.
- Le F1 à 100 ms seul et l'IoU sont donnés à part, sans servir à la décision.
- « Lieux jamais appris » : seulement des séquences retirées de l'apprentissage. Leur calibration est la même que celle de séquences apprises
  (même session d'enregistrement probable) ; l'indépendance des lieux n'est pas prouvée.
- Si la recette est retenue, toutes les mesures passent à l'image i (V1, YOLO et profondeur compris) avant de choisir les réglages.

## Résultat à 3 graines (22/12/2026)
F1 objet moyen : V1 69,7 % (seuil 0,2 ; 40 px ; pic 0,95), aligné 69,3 % (0,4 ; 40 px ; 0,95). Écart **−0,4 point [−2,2 ; +1,5]** : cas (a) non atteint.
À part, sans servir à la décision : F1 à 100 ms 69,6 contre 69,3 ; IoU +3,6 points [+0,8 ; +6,9].
Comme prévu dans les compléments, les graines 3 et 4 sont apprises, puis la même règle est appliquée une seule fois à 5 contre 5.

## Résultat final à 5 graines (22/12/2026)
F1 objet moyen : V1 69,7 % (seuil 0,2 ; 40 px ; pic 0,95), aligné 69,6 % (0,4 ; 40 px ; 0,95). Écart **−0,2 point [−1,5 ; +1,4]** : cas (b).
**Aucun gain de F1 n'est annoncé ; la recette alignée est retenue** parce qu'elle corrige l'association des masques.
À part, sans servir à la décision : F1 à 100 ms 69,7 contre 69,6 ; IoU +3,3 points [+1,1 ; +5,8].
Le réseau livré reste celui de la V1 tant que l'apprentissage sur toutes les séquences, l'INT8 et les réglages ne sont pas faits.
