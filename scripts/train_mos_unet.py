"""Détecteur des objets mobiles : petit U-Net entraîné sur DSEC-MOS.

Entrées (voir ``build_mos_dataset.py``) : grille de voxels des événements gauches (50 ms, 5 tranches) de l'étape, celle
de l'étape d'il y a 100 ms (``--aligne`` : 89, 100 ou 111 ms, au hasard) et celle des événements droits de l'étape, soit
15 canaux. Sortie : probabilité « mobile » par pixel de l'image gauche (demi-résolution). Pas de
symétrie gauche-droite : elle inverserait les disparités.

Protocole par défaut : apprentissage sur ``TRAIN`` (12 séquences, dont les 70 % initiaux de ``09_b``, nuit, répétés 3 fois),
6 époques, dernière époque gardée. Le réseau final a été appris sur GPU avec la même recette (``--aligne``), 19 séquences et
18 époques. Le script affiche aussi le meilleur seuil, la meilleure taille et le meilleur pic sur la validation (``04_e`` et
dernier quart de ``09_b``), pour le masque seul ; les réglages de la chaîne (``LearnedConfig``) ont été choisis sur trois séquences
retirées de l'apprentissage de réseaux d'essai. Le test est fait à part (``evaluate.py``).

Usage :
    python scripts/train_mos_unet.py --tag essai         # écrit models/unet_mos_essai.pt et outputs/unet_mos_essai.json
    python scripts/train_mos_unet.py --tag essai --epochs 1 --train "zurich_city_04_b@0:0.1" --force
    python scripts/train_mos_unet.py --aligne --tag essai   # données de build_mos_dataset.py --aligne : masque i sur
                                                            # l'image i, âge de grille au hasard, lignes ≥ row0
Refuse d'écraser un modèle existant, sauf avec ``--force``.
"""

from __future__ import annotations

from common import DATA, MODELS, OUTPUTS, save_json  # en premier : variables OpenMP, chemin de src

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from evstereo.detection import group_masks
from evstereo.evaluation import match_objects, mos_targets, object_scores
from evstereo.learned import H2, ROWS, LearnedConfig, UNet, keep_confident

TRAIN = ["zurich_city_04_b", "zurich_city_04_c", "zurich_city_04_d", "zurich_city_04_f", "zurich_city_00_a",
         "zurich_city_00_b", "zurich_city_01_c", "zurich_city_01_d", "zurich_city_01_e", "zurich_city_14_b",
         "zurich_city_14_c", "zurich_city_09_b@0:0.7*3"]
VAL = ["zurich_city_04_e", "zurich_city_09_b@0.75:1"]
EV = [0, 1, 2, 3, 4]                                             # canaux de la grille de voxels dans les fichiers


def load_x(f: Path, age: int = 1) -> np.ndarray:
    """Grilles de l'étape, de l'étape précédente (100 ms avant ; la même au début de la séquence) et de droite.
    Données alignées : grille passée n° ``age`` de ``build_mos_dataset.AGES_MS`` (1 : 100 ms)."""
    n, z = int(f.stem), np.load(f)
    if "passe" in z:
        return np.concatenate([z["x"], z["passe"][age], z["droite"]]).astype(np.float32)
    prev = f.with_name(f"{n - 1:04d}.npz")
    return np.concatenate([z["x"][EV], np.load(prev if n > 0 and prev.exists() else f)["x"][EV], z["droite"][EV]]
                          ).astype(np.float32)


def files_of(names, base: str = "mos_dataset"):
    """« seq » : tous les décalages ; « seq_o1 » : un seul ; « seq@0:0.7 » : 70 % initiaux de la séquence ;
    « seq*3 » : exemples répétés 3 fois (rééquilibrage)."""
    out = []
    for n in names:
        n, rep = (n.split("*")[0], int(n.split("*")[1])) if "*" in n else (n, 1)
        n, (a, b) = (n.split("@")[0], map(float, n.split("@")[1].split(":"))) if "@" in n else (n, (0.0, 1.0))
        dirs = sorted(DATA.glob(f"{base}/{n}")) or sorted(DATA.glob(f"{base}/{n}_o*"))
        for d in dirs:
            fs = sorted(d.glob("*.npz"))
            out += fs[int(a * len(fs)):int(b * len(fs))] * rep
    return out


class Crops(torch.utils.data.Dataset):
    """Découpes aléatoires 128 × 192, dans les lignes ≥ ``row0`` ; ``ages`` : nombre d'âges de grille passée tirés."""

    def __init__(self, files, crop=(128, 192), row0: int = 0, ages: int = 0):
        self.files, self.crop, self.row0, self.ages = files, crop, row0, ages

    def __len__(self):
        return len(self.files)

    def __getitem__(self, k):
        f = self.files[k]
        x, y = load_x(f, np.random.randint(self.ages) if self.ages else 1), np.load(f)["y"].astype(np.float32)
        ch, cw = self.crop
        i, j = np.random.randint(self.row0, H2 - ch + 1), np.random.randint(0, x.shape[2] - cw + 1)
        x, y = x[:, i:i + ch, j:j + cw], y[i:i + ch, j:j + cw]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())[None]


def seed_worker(worker_id: int) -> None:
    """Fonction de module (et non lambda) : Windows lance les processus de lecture par « spawn »."""
    np.random.seed(torch.initial_seed() % 2 ** 32)


def loss_fn(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(5.0))
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


def load_eval(files):
    steps = []
    for f in files:
        z = np.load(f)
        steps.append(mos_targets(dict(gt=z["gt"], act=z["act"], x=load_x(f))))
    return steps


@torch.no_grad()
def predict(model, steps, row0: int = 0):
    model.eval()
    for z in steps:
        p = torch.sigmoid(model(torch.from_numpy(z["x"][:, row0:H2 if row0 else None])[None]))[0, 0, :H2 - row0].numpy()
        full = np.zeros(z["gt"].shape, np.float32)
        full[2 * row0:ROWS] = cv2.resize(p, (full.shape[1], ROWS - 2 * row0), interpolation=cv2.INTER_LINEAR)
        z["prob"] = full


def evaluate(steps, thr, min_px, min_peak=0.0):
    """Scores objet du masque seul (objets = groupes de pixels, ``group_masks``)."""
    acc = np.zeros(7)
    for z in steps:
        acc += match_objects(group_masks(keep_confident(z["act"] & (z["prob"] > thr), z["prob"], min_peak), min_px), z)
    return object_scores(acc[:4], len(steps))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=TRAIN)
    ap.add_argument("--val", nargs="+", default=VAL)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tag", default="essai", help="fichiers de sortie : models/unet_mos_<tag>.pt, outputs/unet_mos_<tag>.json")
    ap.add_argument("--aligne", action="store_true", help="données alignées (voir l'en-tête)")
    ap.add_argument("--force", action="store_true", help="écrase le modèle et ses résultats s'ils existent")
    a = ap.parse_args()
    out = MODELS / f"unet_mos_{a.tag}.pt"
    if out.exists() and not a.force:
        raise SystemExit(f"{out} existe déjà : choisir un autre --tag, ou --force pour l'écraser")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    base, row0, ages = ("mos_dataset_aligne", LearnedConfig.row0, 3) if a.aligne else ("mos_dataset", 0, 0)
    tr = files_of(a.train, base)
    print(f"apprentissage : {len(tr)} exemples")
    # chaque processus de lecture a son propre générateur numpy (découpes), dérivé de la graine
    dl = torch.utils.data.DataLoader(Crops(tr, row0=row0, ages=ages), batch_size=a.batch, shuffle=True, num_workers=2,
                                     persistent_workers=True, drop_last=True, worker_init_fn=seed_worker)
    val = load_eval(files_of(a.val, base))
    model = UNet(3 * len(EV))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    hist = []
    for ep in range(a.epochs):
        model.train(); tic = time.time(); tot = 0.0
        for x, y in dl:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward(); opt.step(); sched.step(); tot += loss.item()
        predict(model, val, row0)
        f1 = max(evaluate(val, t, 40)["f1"] for t in (0.3, 0.5, 0.7))
        hist.append(dict(epoque=ep + 1, perte=tot / len(dl), f1_val=f1))
        print(f"époque {ep + 1:2d}  perte {tot / len(dl):.3f}  F1 val {100 * f1:.0f} %  ({time.time() - tic:.0f} s)", flush=True)
    grid = [dict(seuil=t, min_px=m, pic=q, **evaluate(val, t, m, q)) for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
            for m in (20, 40, 100, 200) for q in (0.0, 0.95, 0.98, 0.99, 0.995)]
    sel = max(grid, key=lambda r: r["f1"])
    print(f"réglage sur la validation : seuil {sel['seuil']}, ≥ {sel['min_px']} px, pic ≥ {sel['pic']}, "
          f"P {100 * sel['precision']:.0f} %  R {100 * sel['rappel']:.0f} %  F1 {100 * sel['f1']:.0f} %")
    res = dict(options=dict(epoques=a.epochs, lr=a.lr, seed=a.seed, aligne=a.aligne), apprentissage=a.train, validation=a.val,
               historique=hist, retenu=sel, grille=grid, parametres=sum(p.numel() for p in model.parameters()))
    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out)
    save_json(OUTPUTS / f"unet_mos_{a.tag}.json", res)


if __name__ == "__main__":
    main()
