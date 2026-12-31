# Règles de la chaîne qui utilisent la stéréo (validation seulement)

Deux règles : un objet n'est retenu que s'il a au moins 5 disparités mesurées (exigence 3D), et s'il n'est pas à plus de 4 m
au-dessus de la caméra (filtre de hauteur). Le test et `13_b` n'ont pas été regardés.

Commandes : `python scripts/evaluate.py --split val --ablation hauteur|3d --out outputs/ablation/val_final_sans_<…>.json`,
puis `python scripts/apparie.py --out <json>` (écarts appariés, bootstrap par blocs d'une seconde, mêmes blocs).

## Chaîne finale (23/12/2026, référence `outputs/validation_final.json`)

| Variante | Précision | Rappel | F1 | Objets / étape |
|---|---|---|---|---|
| Chaîne finale (3D exigée + hauteur ≤ 4 m) | 66,7 % | 83,1 % | 74,0 % | 2,21 |
| Sans filtre de hauteur | 66,2 % | 83,1 % | 73,7 % | 2,22 |
| Sans exigence 3D ni filtre de hauteur | 66,1 % | 83,1 % | 73,6 % | 2,23 |

Filtre de hauteur : précision +0,5 pt [0,0 ; 1,7], rappel 0, F1 +0,3 pt [0,0 ; 1,1]. Gain petit et non établi
(`ecarts_apparies_final.json`).
