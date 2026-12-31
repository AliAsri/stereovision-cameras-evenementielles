"""Outils communs aux scripts : chemins absolus, séquence DSEC ouverte, fenêtres d'une étape, vérités DSEC-MOS et LiDAR.
À importer EN PREMIER (avant numpy et torch) : fixe deux variables OpenMP et ajoute ``src`` au chemin des modules."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_BLOCKTIME", "0")        # fils OpenMP de PyTorch endormis aussitôt après chaque appel :
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # sinon ils restent actifs et ralentissent numba et OpenVINO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUTPUTS = ROOT / "outputs"                           # résultats (JSON)
DATA = Path(os.environ.get("EVSTEREO_DATA", Path.home() / "data" / "evstereo"))  # séquences DSEC, un dossier par séquence
MASKS = DATA / "dsec_mos" / "DSEC-MOS" / "gt_mask"   # vérité DSEC-MOS : MASKS / <séquence> / <i>.png
MODELS = DATA / "models"
MODEL = MODELS / "unet_mos_FINAL_s3.pt"              # réseau de la chaîne ; INT8 : même nom, _int8.xml
SPLITS = dict(val=(("zurich_city_04_e", 0.0, 1.0), ("zurich_city_09_b", 0.75, 1.0)),    # séquence, début, fin (parts)
              test=(("zurich_city_13_a", 0.0, 1.0), ("zurich_city_09_e", 0.0, 1.0)),
              nouveau=(("zurich_city_13_b", 0.0, 1.0),))    # gardée de côté : outputs/protocole_test_13_b.md

import json  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from evstereo.io_dsec import (HEIGHT, WIDTH, Camera, Events, EventSlicer, load_calibration,  # noqa: E402
                              load_rectify_map, rectify)
from evstereo.fast import FastPipeline  # noqa: E402
from evstereo.learned import ACTIVE_US, HISTORY_US, ROWS, WIN_US, LearnedStereoPipeline  # noqa: E402


@dataclass
class Seq:
    """Séquence ouverte : horodatages des images (µs), caméra gauche rectifiée, base (m), lecteurs d'événements et
    cartes de rectification (« left », « right »)."""
    name: str
    ts: np.ndarray
    cam: Camera
    B: float
    slicers: dict
    maps: dict

    def events(self, side: str, t0: int, t1: int):
        return rectify(self.slicers[side].get(t0, t1), self.maps[side])

    def raw(self, t1: int) -> tuple:
        """Arguments de ``FastPipeline.step`` pour une étape finissant à ``t1`` : événements bruts et instant."""
        return self.slicers["left"].get(t1 - HISTORY_US - WIN_US, t1), self.slicers["right"].get(t1 - WIN_US, t1), t1

    def step_inputs(self, t1: int, cfg) -> tuple:
        """Arguments de la chaîne de référence (``LearnedStereoPipeline.step``) à ``t1``, et temps (ms) de rectification
        des fenêtres de l'étape (gauche et droite, 50 ms), lecture exclue. La fenêtre gauche d'il y a 100 ms (grille
        passée) n'est pas comptée : dans la chaîne, elle a été rectifiée 100 ms plus tôt."""
        rawl, rawr = (self.slicers[c].get(t1 - 50000, t1) for c in ("left", "right"))
        tic = time.perf_counter()
        evl, evr = rectify(rawl, self.maps["left"]), rectify(rawr, self.maps["right"])
        ms = 1000 * (time.perf_counter() - tic)
        t30 = t1 - cfg.stereo_us
        return (evl, since(evl, t1 - 10000), (since(evl, t30), since(evr, t30)), t1,
                self.events("left", t1 - 150000, t1 - 100000), evr), ms

    def close(self) -> None:
        for s in self.slicers.values():
            s.close()


def open_seq(seq: str, calib: bool = True) -> Seq:
    """``calib=False`` : séquence d'apprentissage sans fichier de calibration (aucune profondeur calculée)."""
    sp = DATA / seq
    cam, B = load_calibration(sp / "calibration" / "cam_to_cam.yaml") if calib else (None, None)
    return Seq(seq, np.loadtxt(sp / "images" / "timestamps.txt", dtype=np.int64), cam, B,
               {s: EventSlicer(sp / "events" / s / "events.h5") for s in ("left", "right")},
               {s: load_rectify_map(sp / "events" / s / "rectify_map.h5") for s in ("left", "right")})


def pipeline(sq: Seq, cfg, model=MODEL, fp32: bool = False, reference: bool = False, **options):
    """Chaîne mesurée (``FastPipeline``), réseau INT8 écrit par ``quantize_int8.py`` (``fp32`` : réseau non quantifié).
    ``reference`` : ``LearnedStereoPipeline``, mêmes objets, étages séparés."""
    model = Path(model)
    options["ov_model"] = None if fp32 else str(model.with_name(model.stem + "_int8.xml"))
    if reference:
        return LearnedStereoPipeline(str(model), sq.cam, sq.B, cfg, engine="openvino", **options)
    return FastPipeline(str(model), sq.maps, sq.cam, sq.B, cfg, **options)


def image_of(mask: Path) -> int:
    """Image à laquelle un masque DSEC-MOS est comparé : celle du même numéro (vérifié sur 7 séquences,
    ``outputs/protocole_alignement.md``)."""
    return int(mask.stem)


def mos_masks(seq: str, ts, lo: float = 0.0, hi: float = 1.0) -> list:
    """Masques DSEC-MOS de la part [lo ; hi[ d'une séquence, dont l'image existe."""
    allm = sorted((MASKS / seq).glob("*.png"))
    return [f for f in allm[int(lo * len(allm)):int(hi * len(allm))] if image_of(f) < len(ts)]


def mos_gt(png) -> np.ndarray:
    """Masque vrai DSEC-MOS en pleine taille (seules les ROWS premières lignes sont annotées)."""
    gt = np.zeros((HEIGHT, WIDTH), bool)
    gt[:ROWS] = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE) > 0
    return gt


def since(ev, t0: int):
    """Événements de ``ev`` (triés par temps) postérieurs à ``t0`` (fin d'une fenêtre plus longue, sans relecture)."""
    i = int(np.searchsorted(ev.t, t0))
    return Events(ev.x[i:], ev.y[i:], ev.t[i:], ev.p[i:])


def active(evl, rows: int = ROWS) -> np.ndarray:
    """Pixels ayant au moins un événement de ``evl`` ; lignes ≥ ``rows`` exclues (défaut : lignes non annotées)."""
    act = np.zeros((HEIGHT, WIDTH), bool)
    act[np.clip(np.rint(evl.y), 0, HEIGHT - 1).astype(int), np.clip(np.rint(evl.x), 0, WIDTH - 1).astype(int)] = True
    act[rows:] = False
    return act


def lidar_index(seq: str) -> dict:
    """Disparités vraies de DSEC (LiDAR, 10 Hz) : horodatage (µs) → fichier PNG."""
    sp = DATA / seq
    td = np.loadtxt(sp / "disparity" / "timestamps.txt", dtype=np.int64)
    pngs = sorted((sp / "disparity" / "event").glob("*.png"), key=lambda p: int(p.stem))
    return {int(t): p for t, p in zip(td, pngs)}


def gt_depth(mask, gtd, valid, f_b, dilate: int = 7):
    """Profondeur vraie (m) d'un objet = f·B / médiane des disparités LiDAR valides sur ses pixels élargis de
    ``dilate`` × ``dilate`` ; None s'il y en a moins de 5. Avec 7 × 7 (comme le regroupement, définition d'origine), la plupart des
    points LiDAR tombent dans l'anneau autour des pixels de l'objet, souvent sur le fond ; avec 3 × 3, ils restent
    sur l'objet (moins d'objets ont une vérité)."""
    g = gtd[cv2.dilate(mask.astype(np.uint8), np.ones((dilate, dilate), np.uint8)).astype(bool) & valid]
    return f_b / float(np.median(g)) if g.size >= 5 else None


def save_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
