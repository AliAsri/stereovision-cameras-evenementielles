"""Distance moyennée, vitesse de la voiture et vitesse réelle des objets, comparées au LiDAR de DSEC (10 Hz).

La chaîne rapide tourne toutes les 12,5 ms, calée sur les instants du LiDAR. Mesures :
    distance : erreur de la distance de l'étape (``xyz``) et de la distance moyennée (``distance``), et variation d'une étape
               à la suivante ;
    voiture  : ``EgoMotion`` contre le recalage de deux nuages LiDAR successifs (ICP) ;
    objets   : ``speed`` contre le déplacement des positions LiDAR de l'objet dans un repère fixe, sur ± 300 ms (5 points au moins,
               réguliers), à moins de 30 m. Intervalle à 95 % : bootstrap par objet.
DSEC ne publie pas la vitesse de la voiture. Le recalage LiDAR a été contrôlé avec les photos : 0,2 km/h d'écart médian.

Usage :
    python scripts/eval_speed.py --out outputs/vitesse_validation.json
"""

from __future__ import annotations

from common import gt_depth, lidar_index, open_seq, pipeline, save_json  # en premier

import argparse

import cv2
import numpy as np
from scipy.spatial import cKDTree

from evstereo.fast import STEP_US
from evstereo.io_dsec import load_disparity
from evstereo.learned import LearnedConfig

SEQS = ("zurich_city_04_e", "zurich_city_09_b")
RANGE_M = 30.0                  # distance au-delà de laquelle la vitesse n'est pas jugée
APPROACH = 0.1                  # approche : au moins 10 % de la distance par seconde


def slope(t, y) -> float:
    i, j = np.triu_indices(len(t), 1)
    return float(np.median((y[j] - y[i]) / (t[j] - t[i])))


def cloud(png, cam, f_b, z_max: float = 60.0) -> np.ndarray:
    d, valid = load_disparity(png)
    v, u = np.nonzero(valid & (d > f_b / z_max))
    z = f_b / d[v, u]
    return np.stack([(u - cam.cx) * z / cam.fx, (v - cam.cy) * z / cam.fy, z], 1)


def register(a, b, x, rng) -> tuple:
    """Rotation et translation (6 valeurs, à partir de ``x``) qui amènent le nuage ``a`` sur ``b`` : ICP point à plan, poids de
    Tukey. Renvoie aussi l'écart médian (m)."""
    a, b = a[rng.permutation(len(a))[:5000]], b[rng.permutation(len(b))[:25000]]
    tree = cKDTree(b)
    q = b[tree.query(b, 12)[1]]
    q = q - q.mean(1, keepdims=True)
    size, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))
    normal, flat = axes[:, :, 0], size[:, 0] < 0.02 * np.maximum(size.sum(1), 1e-9)
    for reach in (2, 2, 1, 1, 0.5, 0.5, 0.3, 0.3, 0.2, 0.2, 0.2):
        rot = cv2.Rodrigues(x[:3])[0]
        p = a @ rot.T + x[3:]
        dist, i = tree.query(p, distance_upper_bound=reach)
        k = np.isfinite(dist)
        k[k] &= flat[i[k]]
        n = normal[i[k]]
        r = np.einsum("ij,ij->i", p[k] - b[i[k]], n)
        w = np.clip(1 - (r / (4.7 * max(1.4826 * np.median(np.abs(r)), 0.01))) ** 2, 0, 1)
        dx = np.linalg.lstsq(np.hstack([np.cross(p[k], n), n]) * w[:, None], -r * w, rcond=None)[0]
        step = cv2.Rodrigues(dx[:3])[0]
        x = np.r_[cv2.Rodrigues(step @ rot)[0].ravel(), step @ x[3:] + dx[3:]]
    return x, float(np.median(np.abs(r)))


def car_motion(times: list, lidar: dict, cam, f_b) -> dict:
    """Instant (µs) → (instant précédent, rotation, translation) : mouvement vrai du décor entre deux nuages LiDAR."""
    out, x, rng, before = {}, None, np.random.default_rng(0), None
    for t0, t1 in zip(times, times[1:]):
        a, b = before if before is not None else cloud(lidar[t0], cam, f_b), cloud(lidar[t1], cam, f_b)
        before = b
        if t1 - t0 > 110_000 or min(len(a), len(b)) < 3000:
            x = None
            continue
        starts = [x] if x is not None else [np.array([0, 0, 0, 0, 0, z]) for z in (0.0, -0.5, -1.0, -1.5)]
        x = min((register(a, b, s, rng) for s in starts), key=lambda r: r[1])[0]
        out[t1] = (t0, cv2.Rodrigues(x[:3])[0], x[3:])
    return out


def true_velocity(t, side, z, i, motion) -> np.ndarray | None:
    """Vitesse vraie au sol (latérale, avant ; m/s) d'un objet à l'étape ``i``, d'après ses distances LiDAR ``z`` et sa position
    latérale ``side`` (X / Z) ; None : mesures trop rares ou irrégulières, ou mouvement de la voiture inconnu."""
    k = np.flatnonzero((np.abs(t - t[i]) <= 300_500) & np.isfinite(z))
    if k.size < 5:
        return None
    s, y = t[k] / 1e6, np.log(z[k])
    if np.std(y - slope(s, y) * s) > 0.05:
        return None
    where = {}
    for direction in (1, -1):                                    # positions ramenées dans le repère de la caméra à l'étape i
        rot, trans, u = np.eye(3), np.zeros(3), t[i]             # X_u = rot · X_i + trans
        path = sorted((t[j] for j in k if (t[j] - t[i]) * direction >= 0), key=lambda v: abs(v - t[i]))
        for v in path:
            while u != v:
                later = u if direction < 0 else next((q for q, m in motion.items() if m[0] == u), None)
                if later not in motion:
                    return None
                u0, r, m = motion[later]
                rot, trans, u = (r @ rot, r @ trans + m, later) if direction > 0 else (r.T @ rot, r.T @ (trans - m), u0)
            j = int(np.flatnonzero(t == v)[0])
            p = np.array([np.median(side[max(j - 3, 0):j + 4]) * z[j], 0, z[j]])
            where[j] = rot.T @ (p - trans)
    w = np.array([where[j] for j in k])
    return np.array([slope(s, w[:, 0]), slope(s, w[:, 2])])


def run(seq: str, n: int) -> tuple:
    """Objets : un tableau par objet suivi ; lignes : instant (µs), distance de l'étape, distance moyennée, vitesse, X / Z,
    distance LiDAR (ou NaN).
    Voiture : instant → vitesse et rotation mesurées. Et le mouvement vrai (``car_motion``)."""
    sq, lidar, tracks, car = open_seq(seq), lidar_index(seq), {}, {}
    pipe = pipeline(sq, LearnedConfig(), background=False)
    f_b = sq.cam.fx * sq.B
    ref = [t for t in sorted(lidar) if t > sq.ts[0] + 200000][:n or None]
    for a, b in zip(ref, ref[1:] + ref[-1:]):
        for t in range(a, max(b - STEP_US // 2, a + 1), STEP_US):
            objects = [o for o in pipe.step(*sq.raw(t)).objects if np.isfinite(o.disp)]
            truth = load_disparity(lidar[t]) if t in lidar else None
            if truth:
                car[t] = pipe.ego.velocity(t)
            for o, (*_, trace) in zip(objects, pipe._known[1]):  # ``trace`` : la même pour un objet d'une étape à l'autre
                z = gt_depth(o.mask, *truth, f_b, 3) if truth else None
                row = (t, o.xyz[2], o.distance, o.speed, o.xyz[0] / o.xyz[2], z or np.nan)
                tracks.setdefault(id(trace), (trace, []))[1].append(row)
    sq.close()
    return [np.array(rows).T for _, rows in tracks.values()], car, car_motion(ref, lidar, sq.cam, f_b)


def summary(parts: list) -> dict:
    """``parts`` : résultats de ``run``, une séquence chacun."""
    step, mean, dist, speed, car, k = [], [], [], [], [], 0
    for tracks, found, motion in parts:
        for t, (t0, _, m) in motion.items():
            if found.get(t) is not None:
                car.append((found[t][0][2], -m[2] / (t - t0) * 1e6))
        for t, z, m, v, side, g in tracks:
            k += 1
            step.append(np.abs(np.diff(z)) / z[:-1])
            mean.append(np.abs(np.diff(m)) / m[:-1])
            for i in np.flatnonzero(np.isfinite(g)):
                near = np.flatnonzero((np.abs(t - t[i]) <= 300_500) & np.isfinite(g))
                dist.append((g[i], z[i], m[i], len(near) >= 5 and slope(t[near] / 1e6, np.log(g[near])) < -APPROACH))
                w = true_velocity(t, side, g, i, motion) if g[i] < RANGE_M else None
                if w is not None:
                    speed.append((k, v[i], np.hypot(*w)))
    g, z, m, near = np.array(dist, float).T
    near = near > 0
    out = {}
    for name, d, var in (("distance_etape", z, step), ("distance_moyennee", m, mean)):
        e = d / g - 1
        out[name] = dict(mesures=len(e), erreur_mediane=np.median(np.abs(e)), sup_25=np.mean(np.abs(e) > 0.25),
                         ecart_signe_approche=np.median(e[near]) if near.any() else None,
                         variation_par_etape=np.mean(np.concatenate(var)))
    v, w = np.array(car).T
    e, fast = 3.6 * np.abs(v - w), w > 2
    out["voiture"] = dict(mesures=len(e), erreur_mediane_kmh=np.median(e), erreur_p90_kmh=np.percentile(e, 90),
                          erreur_relative_mediane=np.median(np.abs(v - w)[fast] / w[fast]), vraie_mediane_kmh=3.6 * np.median(w))
    s = np.array(speed)
    k, v, w = s[np.isfinite(s[:, 1])].T
    e = 3.6 * np.abs(v - w)
    groups, rng = [e[k == q] for q in np.unique(k)], np.random.default_rng(0)
    boot = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(2000)]
    out["objets"] = dict(mesures=len(e), sans_vitesse=len(s) - len(e), objets=len(groups), erreur_mediane_kmh=np.median(e),
                         ic95_kmh=list(np.percentile(boot, (2.5, 97.5))), erreur_p75_kmh=np.percentile(e, 75),
                         biais_kmh=3.6 * np.median(v - w), vraie_mediane_kmh=3.6 * np.median(w))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=list(SEQS), choices=list(SEQS))
    ap.add_argument("--n", type=int, default=0, help="instants LiDAR au plus par séquence (0 = tous)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts = {s: run(s, a.n) for s in a.seqs}
    res = {s: summary([p]) for s, p in parts.items()}
    if len(parts) > 1:
        res["ensemble"] = summary(list(parts.values()))
    save_json(a.out, res)
    for name, r in res.items():
        print(f"\n{name}")
        for c in ("distance_etape", "distance_moyennee"):
            q = r[c]
            print(f"  {c:<18}{q['mesures']:>5} mesures : erreur médiane {100 * q['erreur_mediane']:.1f} %, "
                  f"> 25 % {100 * q['sup_25']:.1f} %, variation par étape {100 * q['variation_par_etape']:.1f} %")
        q = r["voiture"]
        print(f"  {'voiture':<18}{q['mesures']:>5} mesures : erreur médiane {q['erreur_mediane_kmh']:.1f} km/h "
              f"({100 * q['erreur_relative_mediane']:.1f} %), vraie vitesse médiane {q['vraie_mediane_kmh']:.0f} km/h")
        q = r["objets"]
        print(f"  {'objets':<18}{q['mesures']:>5} mesures ({q['objets']} objets) : erreur médiane {q['erreur_mediane_kmh']:.1f} km/h "
              f"[{q['ic95_kmh'][0]:.1f} ; {q['ic95_kmh'][1]:.1f}], vraie vitesse médiane {q['vraie_mediane_kmh']:.0f} km/h")


if __name__ == "__main__":
    main()
