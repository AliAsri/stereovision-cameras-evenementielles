"""Évaluation de la détection de la chaîne sur DSEC-MOS, à chaque masque (toutes les 50 ms).

Les temps ne sont pas mesurés ici : des étapes espacées de 50 ms relisent tous leurs événements, alors qu'au pas fixe la
chaîne ne lit que les nouveaux. Calcul, réaction et comparaison avec YOLO : ``bench_reaction.py``.

Détection (``evaluation.match_objects``, objets tels que la chaîne les forme) : métrique plusieurs-à-un, un-à-un et
IoU pixel ; intervalles à 95 % par bootstrap en blocs d'une seconde (20 étapes ; les étapes voisines sont corrélées).

Détection précoce (``evaluation.track_step``) : délai de première détection des objets vrais apparus pendant la
séquence, et rappel selon la vitesse apparente de l'objet dans l'image (déplacement de son centre entre deux masques).

Mesures de l'article DSEC-MOS (Zhou et al., 2024 ; segmentation vidéo, DAVIS) : J (IoU des masques) et F (contours, à
0,008 × diagonale près), moyenne et « recall » (part des étapes à plus de 0,5), sur les 440 lignes annotées ; le masque
prédit est l'union des enveloppes convexes des objets détectés.

Usage :
    python scripts/evaluate.py --split val  --out <json>    # validation : 04_e, dernier quart de 09_b
    python scripts/evaluate.py --split test --out <json>    # test : 13_a (jour), 09_e (nuit)
    python scripts/evaluate.py --split nouveau --out <json> # second test : 13_b (jour)
"""

from __future__ import annotations

from common import (ACTIVE_US, HEIGHT, MODEL, SPLITS, active, image_of, mos_gt, mos_masks, open_seq, pipeline,  # en premier
                    save_json)

import argparse

import numpy as np

from evstereo.evaluation import (block_bootstrap, delay_summary, first_detection_delays,
                                 hull_mask, match_objects, mos_targets, object_scores, region_contour, track_step)
from evstereo.learned import ROWS, LearnedConfig

SPEED_BINS = (0, 30, 70, np.inf)         # vitesse apparente (px/s) : tertiles de la validation, arrondis
TOL_F = round(0.008 * np.hypot(640, ROWS))   # tolérance des contours (DAVIS) : 6 px


def run(seq: str, lo: float, hi: float, a) -> dict:
    sq, cfg = open_seq(seq), LearnedConfig()
    if a.ablation in ("hauteur", "3d"):                          # étude d'ablation (validation seulement)
        cfg.max_height_m = 0.0
    if a.ablation == "3d":
        cfg.min_disp = 0
    pipe = pipeline(sq, cfg, a.model, a.fp32)
    masks = mos_masks(seq, sq.ts, lo, hi)[:a.n or None]
    cnt, frac_q, frac_m, n_obj = [], [], [], []
    suivi, vitesses, jf = {}, [], []
    for n, f in enumerate(masks):
        t1 = int(sq.ts[image_of(f)])
        evl = sq.events("left", t1 - ACTIVE_US, t1)
        act, n_act = active(evl), max(int(active(evl, HEIGHT).sum()), 1)
        z = mos_targets(dict(gt=mos_gt(f), act=act))
        r = pipe.step(*sq.raw(t1))
        cnt.append(match_objects([o.mask for o in r.objects], z))
        det = np.zeros_like(act)
        for o in r.objects:
            det |= o.mask
        vitesses += [(20 * m, f) for m, f in track_step(z["gt"], act, det, suivi, n) if m is not None]   # px/s
        jf.append(region_contour(hull_mask([o.mask for o in r.objects], act.shape)[:ROWS], z["gt"][:ROWS], TOL_F))
        frac_q.append(r.moving.sum() / n_act)
        frac_m.append((r.disp > 0).sum() / n_act)
        n_obj.append(len(r.objects))
        print(f"\r{seq} : étape {n + 1}/{len(masks)}", end="", flush=True)
    print()
    sq.close()
    return dict(etapes=len(masks), detection=object_scores(np.sum(cnt, 0), len(cnt)), comptes_par_etape=np.asarray(cnt).tolist(),
                pixels_masque=float(np.mean(frac_q)), pixels_apparies=float(np.mean(frac_m)),
                objets_par_etape=float(np.mean(n_obj)),
                delais_premiere_detection=first_detection_delays(suivi.get("pistes", {})),
                vitesse_retrouve=vitesses, davis=davis_scores(jf))


def davis_scores(jf) -> dict:
    j, f = np.asarray(jf).T
    return dict(J_moyenne=float(j.mean()), J_recall=float((j > 0.5).mean()), F_moyenne=float(f.mean()),
                F_recall=float((f > 0.5).mean()), JF_moyenne=float((j.mean() + f.mean()) / 2))


def speed_recall(rows) -> list:
    """Rappel des objets vrais par tranche de vitesse apparente (``SPEED_BINS``) : [bas, haut, objets, rappel]."""
    v = np.asarray(rows, float).reshape(-1, 2)
    out = []
    for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        k = (v[:, 0] >= lo) & (v[:, 0] < hi)
        out.append([lo, hi, int(k.sum()), float(v[k, 1].mean()) if k.any() else None])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLITS), required=True)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--n", type=int, default=0, help="étapes au plus par séquence (0 = toutes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp32", action="store_true", help="réseau non quantifié (défaut : INT8, scripts/quantize_int8.py)")
    ap.add_argument("--ablation", choices=["hauteur", "3d"],
                    help="hauteur : sans filtre de hauteur ; 3d : ni filtre de hauteur ni disparités requises")
    a = ap.parse_args()
    seqs = SPLITS[a.split]
    res = {s: run(s, lo, hi, a) for s, lo, hi in seqs}
    per = [np.asarray(res[s]["comptes_par_etape"]) for s, _, _ in seqs]
    n = sum(len(p) for p in per)
    for s, _, _ in seqs:
        res[s]["premiere_detection"] = delay_summary(res[s]["delais_premiere_detection"])
        res[s]["rappel_par_vitesse"] = speed_recall(res[s]["vitesse_retrouve"])
    res["total"] = dict(object_scores(np.sum([p.sum(0) for p in per], 0), n),
                        ic95=block_bootstrap(per, block=20),             # blocs d'une seconde
                        premiere_detection=delay_summary(sum((res[s]["delais_premiere_detection"] for s, _, _ in seqs),
                                                             [])),
                        rappel_par_vitesse=speed_recall(sum((res[s]["vitesse_retrouve"] for s, _, _ in seqs), [])))
    save_json(a.out, res)

    pc = lambda v: f"{100 * v:5.1f}"  # noqa: E731
    print(f"\n{'séquence':<18}{'P':>7}{'R':>7}{'F1':>7}"
          f"{'F1 1:1':>8}{'IoU':>7}")
    for s, _, _ in seqs:
        D = res[s]["detection"]
        print(f"{s:<18}{pc(D['precision']):>7}{pc(D['rappel']):>7}{pc(D['f1']):>7}{pc(D['f1_1a1']):>8}{pc(D['iou_pixels']):>7}")
        print(f"{'':<18}masque {100 * res[s]['pixels_masque']:.1f} % des pixels actifs")
    T = res["total"]
    print(f"{'total':<18}{pc(T['precision']):>7}{pc(T['rappel']):>7}{pc(T['f1']):>7}"
          f"{pc(T['f1_1a1']):>8}{pc(T['iou_pixels']):>7}")
    print(f"IC 95 % (blocs d'1 s) : F1 [{pc(T['ic95']['f1'][0])} ; {pc(T['ic95']['f1'][1])}]")
    for s in [s for s, _, _ in seqs] + ["total"]:
        P = res[s]["premiere_detection"]
        print(f"{s:<18}nouveaux objets {P['objets']} : retrouvés dès l'apparition {pc(P['part_des_0'])} %, "
              f"<= 1 étape {pc(P['part_des_1'])} %, <= 4 étapes {pc(P['part_des_4'])} %, jamais {P['jamais']} ; "
              "rappel par vitesse " + ", ".join(f"[{lo:g} ; {hi:g}[ px/s : {pc(r) if r is not None else '  —  '} % "
                                               f"({k})" for lo, hi, k, r in res[s]["rappel_par_vitesse"]))
    for s, _, _ in seqs:
        Dv = res[s]["davis"]
        print(f"{s:<18}DAVIS : J {pc(Dv['J_moyenne'])} (recall {pc(Dv['J_recall'])}), F {pc(Dv['F_moyenne'])} "
              f"(recall {pc(Dv['F_recall'])}), J&F {pc(Dv['JF_moyenne'])}")
    print(f"détail : {a.out}")


if __name__ == "__main__":
    main()
