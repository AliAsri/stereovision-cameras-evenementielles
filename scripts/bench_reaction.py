"""Temps de calcul et de réaction de la chaîne et de YOLO, mesurés tour à tour sur les mêmes passages.

Chaque tour prend ``--n`` images consécutives d'une séquence ; toutes les méthodes les traitent l'une après l'autre, dans un
ordre qui change d'un tour à l'autre, pour que les variations de l'ordinateur les touchent également. Images lues avant la
mesure ; les premières étapes de chaque tour (``SKIP``) ne sont pas comptées. À lancer sur un ordinateur au repos.

- Chaîne : ``FastPipeline.step`` en entier, des événements bruts (déjà en mémoire) aux objets 3D, un pas tous les ``STEP_US``
  = 12,5 ms pendant la durée des images du tour.
- YOLO : de l'image décodée aux boîtes, derrière une caméra de 20 à 1000 images/s.
- Réaction : même calcul pour les deux (``eval_frames.frame_reaction``) : attente du prochain pas ou de la prochaine image, puis
  calcul ; un pas ou une image est sauté si le calcul précédent n'est pas fini.
- Écart de réaction : YOLO moins chaîne ; intervalle à 95 % par tirage des tours.

    python scripts/bench_reaction.py --split test --out outputs/reaction_test.json
"""

from __future__ import annotations

from common import MASKS, MODELS, SPLITS, image_of, open_seq, pipeline, save_json  # en premier : variables OpenMP

import argparse
import time

import cv2
import numpy as np

import eval_frames as ef
from evstereo.fast import STEP_US, _slice
from evstereo.io_dsec import Events
from evstereo.learned import LearnedConfig

YOLO = {"YOLO11n INT8": "yolo11n_480x640_int8_openvino_model", "YOLO26n INT8": ef.YOLO_DIR}   # dans MODELS
CHAIN, FPS, SKIP = "chaîne", (20, 30, 60, 1000), 5


def reaction(name: str, rounds: list, fps: int) -> float:
    return ef.frame_reaction(np.concatenate(rounds), STEP_US / 1000 if name == CHAIN else 1000 / fps, 20000)["reaction_moyenne"]


def chain_steps(sq, t0: int, t1: int) -> list:
    """Arguments de ``FastPipeline.step`` tous les ``STEP_US`` de ``t0`` à ``t1``, pris dans des événements déjà lus."""
    left, right = (sq.slicers[s].get(t0 - 150000, t1) for s in ("left", "right"))
    return [(Events(*_slice(left, t - 150000, t)), Events(*_slice(right, t - 50000, t)), t) for t in range(t0, t1 + 1, STEP_US)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val", help="test : les trois séquences de test")
    ap.add_argument("--tours", type=int, default=12)
    ap.add_argument("--n", type=int, default=40, help="images par tour")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    parts = SPLITS["val"] if a.split == "val" else SPLITS["test"] + SPLITS["nouveau"]
    images, seqs, chains = {}, {}, {}
    for seq, lo, hi in parts:
        f = sorted((MASKS / seq).glob("*.png"))
        images[seq] = [image_of(m) for m in f[int(lo * len(f)):int(hi * len(f))]]
        seqs[seq] = open_seq(seq)
        chains[seq] = pipeline(seqs[seq], LearnedConfig())
    yolo = {}
    for name, d in YOLO.items():
        if (MODELS / d).exists():
            ef.YOLO_DIR = d
            yolo[name] = ef.Detector("yolo")
    names = [CHAIN, *yolo]
    blocks = [(s, K[int(i):int(i) + a.n]) for s, K in images.items()
              for i in np.linspace(0, len(K) - a.n, -(-a.tours // len(images)))][:a.tours]

    T = {k: [] for k in names}                                   # méthode -> temps (ms) de chaque tour
    for t, (seq, K) in enumerate(blocks):
        bgr = [cv2.imread(str(ef.RGB / seq / f"{k:06d}.png")) for k in K]
        rgb = [im[..., ::-1].copy() for im in bgr]
        steps = chain_steps(seqs[seq], int(seqs[seq].ts[K[0]]), int(seqs[seq].ts[K[-1]]))
        for name in names[t % len(names):] + names[:t % len(names)]:
            ms = []
            run, args = (chains[seq].step, steps) if name == CHAIN else (yolo[name], list(zip(rgb, bgr)))
            for a_ in args:
                tic = time.perf_counter()
                run(*a_)
                ms.append(1000 * (time.perf_counter() - tic))
            T[name].append(ms[SKIP:])
        print(f"tour {t + 1}/{len(blocks)}", {k: round(float(np.mean(v[-1])), 1) for k, v in T.items()}, flush=True)

    rng, n = np.random.default_rng(0), len(blocks)
    draws = [rng.integers(0, n, n) for _ in range(300)]
    pick = lambda name, i: [T[name][j] for j in i]  # noqa: E731
    res = {}
    for name in names:
        c = np.concatenate(T[name])
        r = res[name] = dict(calcul=float(c.mean()), p95=float(np.percentile(c, 95)),
                             reaction={fps: reaction(name, T[name], fps) for fps in FPS})
        line = f"{name:<14} calcul {r['calcul']:5.1f}  réaction"
        if name != CHAIN:
            gap = lambda i, fps: reaction(name, pick(name, i), fps) - reaction(CHAIN, pick(CHAIN, i), fps)  # noqa: E731
            r["ecart"] = {fps: [gap(range(n), fps), *np.percentile([gap(i, fps) for i in draws], [2.5, 97.5])] for fps in FPS}
        for fps in FPS:
            line += f"  {fps} i/s {r['reaction'][fps]:5.1f}"
            if name != CHAIN:
                line += " ({:+.1f} [{:+.1f} ; {:+.1f}])".format(*r["ecart"][fps])
        print(line)
    save_json(a.out, dict(split=a.split, resultats=res, temps=T))


if __name__ == "__main__":
    main()
