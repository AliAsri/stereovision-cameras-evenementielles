# Distance limitée par la taille de l'objet : protocole (écrit le 23/12/2026, avant d'essayer une variante)

**Défaut** : des objets bien détectés sont placés beaucoup trop près. La hauteur de leur boîte, à cette distance, ferait moins de
50 cm (H = h · Z / f). Cause, mesurée sur `04_e`, `09_b`, `09_c` et `10_a` : les faux appariements de StereoBM s'étalent sur 0 à 159 px, alors
que la vraie disparité est petite ; un faux pic donne donc une distance trop courte. Sur ces quatre séquences, 230 objets de moins
de 50 cm ont une vérité LiDAR ; 186 sont placés plus de 1,33 fois trop près. La bonne disparité est souvent dans l'histogramme.

**Correction essayée** : la position 3D est calculée sur les seules disparités qui donnent à la boîte une hauteur d'au moins `Hmin`
(d ≤ h · B / Hmin) et, en option, d'au plus `Hmax`. S'il en reste moins de 5, la distance ne change pas. Le choix de garder ou d'écarter un
objet se fait avant et ne change pas : les détections restent identiques.

**Variantes** : `Hmin` = 0,3 ; 0,5 ; 0,7 ; 1,0 m, sans `Hmax` ou avec `Hmax` = 4,5 m. Aucune autre.

**Mesure** : part des objets placés à plus de 25 % de la distance LiDAR (points intérieurs, 3 × 3, au moins 5), tous objets détectés.
- Choix sur `09_c` et `10_a` (nuit) : la plus basse des parts, moyenne des deux séquences.
- Confirmation, une seule variante, sur `04_e` (jour) et `09_b` (nuit).

**Sécurité** : un objet à moins de 15 m d'après le LiDAR ne doit pas être annoncé plus loin plus souvent : +1 point au plus, au choix
comme à la confirmation. Une variante qui dépasse est écartée.

**Décision** : retenue si, à la confirmation, la part baisse avec un intervalle à 95 % (écart apparié, blocs de 5 s) entièrement sous 0, si la
sécurité est respectée et si l'erreur médiane ne monte pas de plus de 0,5 point. Sinon la chaîne reste comme elle est.

Le test (`13_a`, `09_e`, `13_b`) ne sert à aucun choix. Les tailles impossibles y ont été comptées avant ce protocole (39 sur 527 dans `13_a`) :
c'est ce qui a révélé le défaut. Si la correction est retenue, la profondeur de `09_e` y est mesurée une fois.

## Résultat (23/12/2026)
**Choix** (`09_c` / `10_a`, part à plus de 25 %) : sans correction 23,8 / 33,9 %. La règle de sécurité est lue par séquence, la lecture la plus
stricte. `Hmin` 0,5 avec `Hmax` 4,5 a la meilleure moyenne (25,4 %) mais dépasse la sécurité sur `09_c` (+1,3 point) : écartée. Meilleure variante
admise : **`Hmin` 0,3 m, `Hmax` 4,5 m** (21,4 / 30,5 %, moyenne 25,9 % contre 28,9 %).

**Confirmation** (`04_e` et `09_b`, 656 objets) : 19,8 % → 18,3 %, écart **−1,5 point [−2,6 ; −1,0]**. Erreur médiane 6,5 → 6,4 %. Objets proches
annoncés plus loin : 2,3 % avant et après. **Retenue selon la règle.** Réserves : l'intervalle repose sur 7 blocs seulement ; de jour (`04_e`),
la part ne passe que de 9,3 à 8,9 %, soit un objet, et le gain n'y est pas établi.

**Contrôles** (validation, 359 étapes) : détections identiques à toutes les étapes, temps inchangé (écart médian 0,004 ms).

**Test de nuit, une fois** (objets mobiles, vérité 7 × 7, 548 objets) : plus de 25 % d'erreur 31,8 → 27,9 % ; médiane 9,3 → 8,8 % ; annonces
« proche » fausses 100 sur 164 → 79 sur 142 ; objets proches annoncés plus loin 4 → 5 sur 68.
