"""Jeu de données DSEC-MOS du détecteur (une étape de 100 ms = un exemple).

Pour chaque étape, à demi-résolution (lignes annotées 0..439 → 220 lignes, complétées à 224) : la grille de voxels
des événements gauches (50 ms, 5 tranches, polarité signée, log ; ``x``), celle des événements droits (``droite``) et
le masque vrai (``y``) ; à pleine résolution, pour l'évaluation au niveau objet : masque vrai (``gt``) et pixels
actifs sur 10 ms (``act``).
``--offset 0`` et ``--offset 1`` donnent deux suites indépendantes sur les masques pairs / impairs.

``--aligne`` (réseau final, ``outputs/protocole_alignement.md``) : fenêtre finissant à l'image i du masque i,
et non à l'image i + 1 ; lignes lues par la chaîne seulement ; grilles passées d'âge ``AGES_MS`` (``passe``).

Usage :
    python scripts/build_mos_dataset.py zurich_city_04_c --offset 0
    python scripts/build_mos_dataset.py zurich_city_04_c --offset 0 --aligne
"""

from __future__ import annotations

from common import DATA, MASKS, active, mos_gt  # en premier : variables OpenMP, chemin de src

import argparse
from pathlib import Path

import cv2
import numpy as np

from evstereo.io_dsec import EventSlicer, load_rectify_map, rectify
from evstereo.learned import H2, HP, ROWS, W2, LearnedConfig, voxel

AGES_MS = (89, 100, 111)         # âges de la grille passée (``--aligne``) : en boucle réelle, 100 ms à une demi-étape près


def half(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img[:ROWS].astype(np.float32), (W2, H2), interpolation=cv2.INTER_AREA)


def build(seq: str, offset: int, n_max: int, out: Path, masks: Path, aligne: bool = False) -> None:
    sp = DATA / seq
    ts = np.loadtxt(sp / "images" / "timestamps.txt", dtype=np.int64)
    sl, sr = (EventSlicer(sp / "events" / c / "events.h5") for c in ("left", "right"))
    rm, rmr = (load_rectify_map(sp / "events" / c / "rectify_map.h5") for c in ("left", "right"))
    dst = out / f"{seq}_o{offset}"
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(masks.glob("*.png"))[offset::2]
    files = files[:n_max] if n_max else files
    for n, f in enumerate(files):
        i = int(f.stem)
        if i + 1 >= len(ts):
            break
        t1 = int(ts[i if aligne else i + 1])
        r0 = LearnedConfig.row0 if aligne else 0

        def grid(s, m, t):
            g = np.zeros((5, HP, W2), np.float16)
            g[:, r0:H2] = voxel(rectify(s.get(t - 50000, t), m), t, row0=r0)
            return g

        extra = dict(passe=np.stack([grid(sl, rm, t1 - 1000 * a) for a in AGES_MS])) if aligne else {}
        gt = mos_gt(f)
        y = np.zeros((HP, W2), np.uint8)
        y[:H2] = half(gt.astype(np.float32)) > 0.25
        np.savez_compressed(dst / f"{n:04d}.npz", x=grid(sl, rm, t1), droite=grid(sr, rmr, t1), **extra, y=y,
                             gt=gt, act=active(rectify(sl.get(t1 - 10000, t1), rm)))
        print(f"\r{seq} o{offset} : étape {n + 1}/{len(files)}", end="", flush=True)
    print()
    sl.close()
    sr.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs", nargs="+")
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--n", type=int, default=0, help="étapes au plus (0 = toute la séquence)")
    ap.add_argument("--aligne", action="store_true", help="masque i associé à l'image i (voir l'en-tête)")
    ap.add_argument("--out", help="défaut : mos_dataset, ou mos_dataset_aligne avec --aligne")
    ap.add_argument("--masks", default=str(MASKS))
    a = ap.parse_args()
    for s in a.seqs:
        build(s, a.offset, a.n, Path(a.out or DATA / ("mos_dataset_aligne" if a.aligne else "mos_dataset")), Path(a.masks) / s,
              a.aligne)


if __name__ == "__main__":
    main()
