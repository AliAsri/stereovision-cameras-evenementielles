"""Objets mobiles 3D : regroupement des pixels signalés mobiles et position 3D par la disparité.

Méthode volontairement simple : pixels signalés → dilatation (``DILATE_PX``) → composantes connexes (OpenCV) ;
chaque composante assez grande est un objet, dont la profondeur vient des disparités connues sur ses pixels signalés
(disparité la plus fréquente, ``mode_disparity``), et la position 3D le point du centre de l'objet à cette
profondeur. D'une étape à l'autre, ``steady_distances`` suit chaque objet : distance sans saut,
moyenne à afficher, vitesse réelle et alerte d'approche.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field

import cv2
import numpy as np

from .io_dsec import Camera

DILATE_PX = 7   # côté (px) du carré de dilatation qui regroupe les pixels signalés en objets
D_MAX = 160     # disparités cherchées par la stéréo : 0 à D_MAX − 1 (px), soit des objets à 2,2 m ou plus
MAX_JUMP = 1.25     # rapport entre deux distances successives d'un objet, au-delà duquel il faut une confirmation
MEMORY_US = 60000   # âge maximal (µs) des objets gardés pour cette comparaison
TTC_S = 4.0                     # alerte d'approche : temps avant contact (s) et distance (m) au-dessous desquels elle s'allume
RANGE_M = 30.0
TRACK_US = (200000, 500000)     # durée de suivi (µs) sur laquelle l'approche est mesurée : minimale, maximale
MEAN_US = 100000                # durée (µs) sur laquelle la distance affichée est moyennée
# vitesse affichée : suivi nécessaire, durée de la moyenne, temps minimal entre deux changements (µs) ; écart qui la fait changer (m/s)
SPEED_US, SPEED_GAP = (400000, 250000, 100000), 5 / 3.6
ALERT_STEPS, HOLD_US = 4, 100000    # étapes de suite avant d'allumer l'alerte ; durée (µs) sans approche avant de l'éteindre


def mode_disparity(d: np.ndarray) -> float:
    """Disparité la plus fréquente : histogramme à pas de 1 px, chaque case cumulée avec ses deux voisines, puis
    médiane des valeurs à ±1,5 px du pic. Les appariements faux (nombreux de nuit) s'étalent sur toute la plage et
    tirent la médiane ; ils déplacent peu le pic."""
    h = np.convolve(np.bincount(np.rint(d).astype(np.int64)), np.ones(3), "same")
    b = int(np.argmax(h))
    return float(np.median(d[np.abs(d - b) <= 1.5]))


@dataclass
class Object3D:
    box: tuple[int, int, int, int]   # x, y, largeur, hauteur (px)
    mask: np.ndarray                 # pixels signalés de l'objet (H, W)
    disp: float                      # disparité de l'objet (px), après ``steady_distances`` dans les deux chaînes
    xyz: np.ndarray                  # position 3D du centre (m, repère caméra gauche rectifiée)
    at_limit: bool = False           # disparité dans les 5 derniers px de la plage : l'objet est à cette distance ou plus près
    distance: float = float("nan")   # distance Z à afficher (m) : moyenne sur ``MEAN_US`` ; ``xyz`` reste celle de l'étape
    speed: float = float("nan")      # vitesse réelle, par rapport au sol, à afficher (m/s) ; NaN : pas encore mesurée
    ttc: float = float("nan")        # temps (s) avant d'arriver à hauteur de l'objet ; inf : pas d'approche ; NaN : pas encore mesuré
    approaching: bool = False        # alerte d'approche : l'objet peut passer à côté, ce n'est pas une collision prévue


@dataclass
class Trace:
    """Passé d'un objet suivi : instants (µs), ln(disparité) et position latérale (X / Z) des 500 dernières ms, étapes de suite
    en approche, dernière approche, alerte."""
    t: list = field(default_factory=list)
    log_disp: list = field(default_factory=list)
    side: list = field(default_factory=list)
    speeds: list = field(default_factory=list)                   # vitesses mesurées : instant, valeur, poids
    shown: tuple | None = None                                   # vitesse affichée : instant du dernier changement, valeur
    run: int = 0
    last: int = 0
    on: bool = False


def group_masks(moving: np.ndarray, min_px: int, dilate_px: int = DILATE_PX) -> list[np.ndarray]:
    """Pixels signalés regroupés comme dans ``detect_objects`` (dilatation, composantes connexes), sans 3D : un masque
    par groupe d'au moins ``min_px`` pixels (choix du seuil du détecteur pendant l'apprentissage)."""
    n, lab = cv2.connectedComponents(cv2.dilate(moving.astype(np.uint8), np.ones((dilate_px, dilate_px), np.uint8)),
                                     connectivity=8)
    out = [(lab == i) & moving for i in range(1, n)]
    return [m for m in out if m.sum() >= min_px]


def detect_objects(moving: np.ndarray, disp: np.ndarray, cam: Camera, baseline_m: float,
                   dilate_px: int = DILATE_PX, min_px: int = 20, min_disp: int | None = None,
                   max_height_m: float | None = None, min_obj_disp: float = 0.0,
                   d_max: int = D_MAX, size_m: tuple | None = None) -> list[Object3D]:
    """``moving`` : pixels signalés mobiles ; ``disp`` : carte de disparité (0 = inconnue) ;
    ``min_disp`` : disparités connues requises par objet (défaut : la moitié de ``min_px``) ;
    ``max_height_m`` : objet écarté si son centre est à plus de cette hauteur au-dessus de la caméra (axe y vers le
    bas) : les objets mobiles d'une scène routière restent près du sol ; un « objet » placé haut est une façade, un
    arbre, ou une disparité presque nulle (profondeur absurde) ; None ou 0 : pas de filtre ;
    ``min_obj_disp`` : la position 3D est recalculée avec les seules disparités ≥ ce seuil (px) s'il en reste
    ``min_disp`` (une disparité de 1–3 px est souvent un faux appariement, qui place l'objet très loin) ; le test de
    hauteur utilise la disparité de toutes les valeurs, ce qui écarte aussi ces objets à profondeur absurde ;
    ``d_max`` : plage de la stéréo, pour signaler les objets à sa limite (``at_limit``). Un objet nettement plus proche
    que la limite n'est pas toujours signalé : ses faux appariements peuvent tomber n'importe où dans la plage ;
    ``size_m`` : de même, seules les disparités qui donnent à la boîte une hauteur (m) dans cet intervalle placent l'objet : un faux
    pic, presque toujours à une disparité trop grande, le mettrait trop près (``outputs/protocole_distance.md``)."""
    k = np.ones((dilate_px, dilate_px), np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(moving.astype(np.uint8), k), connectivity=8)
    need = min_px // 2 if min_disp is None else min_disp
    out = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i, :4])
        win = (slice(y, y + h), slice(x, x + w))         # boîte de la composante : on ne parcourt pas toute l'image
        mc = (lab[win] == i) & moving[win]
        if mc.sum() < min_px:
            continue
        o = make_object((x, y, w, h), mc, disp[win][mc], moving.shape, cam, baseline_m, need, max_height_m, min_obj_disp,
                        d_max, size_m)
        if o is not None:
            out.append(o)
    return out


def make_object(box, mc, d, shape, cam: Camera, baseline_m: float, need: int, max_height_m: float | None,
                min_obj_disp: float, d_max: int, size_m: tuple | None = None) -> Object3D | None:
    """Objet 3D d'un groupe de pixels ``mc`` (dans la boîte ``box``) et de leurs disparités ``d`` (≤ 0 : inconnue) ; None si
    le groupe est écarté (moins de ``need`` disparités, ou trop haut). Règles décrites dans ``detect_objects``."""
    d = d[d > 0]
    if d.size < need:
        return None
    x, y, w, h = box
    m = np.zeros(shape, bool)
    m[y:y + h, x:x + w] = mc
    if d.size == 0:                                       # min_disp = 0 (étude d'ablation) : objet gardé sans 3D
        return Object3D(box, m, float("nan"), np.full(3, np.nan))
    dm = mode_disparity(d)
    ys, xs = np.nonzero(mc)
    u, v = xs.mean() + x, ys.mean() + y
    xyz = _point(cam, baseline_m, u, v, dm)
    if max_height_m and xyz[1] < -max_height_m:
        return None
    limits = [(min_obj_disp, np.inf)]
    if size_m:
        k = h * cam.fx * baseline_m / cam.fy              # disparité d'un objet de 1 m de haut
        limits.append((k / size_m[1], k / size_m[0]))
    for lo, hi in limits:                                 # position : disparités plausibles, s'il en reste assez
        d2 = d[(d >= lo) & (d <= hi)]
        if max(need, 1) <= d2.size < d.size:              # max(…, 1) : cas min_disp = 0 (ablation)
            d, dm = d2, mode_disparity(d2)
            xyz = _point(cam, baseline_m, u, v, dm)
    return Object3D(box, m, dm, xyz, dm >= d_max - 5)


def steady_distances(objects: list[Object3D], past: list, t_us: int, d_max: int = D_MAX, ego: tuple | None = None) -> list:
    """Empêche la distance d'un objet suivi de sauter : un changement de plus de ``MAX_JUMP`` n'est accepté que si l'étape
    suivante le confirme ; en attendant, l'objet garde sa distance précédente. Un objet nouveau garde sa distance immédiate.
    ``past`` et la valeur rendue : (boîte, disparité gardée, disparité refusée ou None, ``Trace``) des objets d'une étape. Un
    objet est lié à celui de l'étape précédente dont la boîte le recouvre le mieux (IoU ≥ 0,3), chacun ne servant qu'une fois.
    La distance gardée à l'instant ``t_us`` sert ensuite à la moyenne, à la vitesse et à l'alerte d'approche (``_follow``).
    ``ego`` : vitesse et rotation de la voiture (``EgoMotion.velocity``) ; sans elles, pas de vitesse d'objet."""
    pairs = sorted(((_iou(o.box, p[0]), i, j) for i, o in enumerate(objects) for j, p in enumerate(past)), reverse=True)
    link = {}
    for v, i, j in pairs:
        if v >= 0.3 and i not in link and j not in link.values():
            link[i] = j
    known = []
    for i, o in enumerate(objects):
        if np.isnan(o.disp):
            continue
        new, refused, trace = o.disp, None, Trace()
        if i in link:
            _, kept, waiting, trace = past[link[i]]
            if _jump(new, kept) and (waiting is None or _jump(new, waiting)):
                refused = new
                o.xyz, o.disp, o.at_limit = o.xyz * (new / kept), kept, kept >= d_max - 5
        _follow(o, trace, t_us, ego)
        known.append((o.box, o.disp, refused, trace))
    return known


def _follow(o: Object3D, trace: Trace, t_us: int, ego: tuple | None) -> None:
    """Distance moyennée, vitesse, temps avant contact et alerte. La disparité d varie comme 1 / distance : la pente de ln(d) est
    la vitesse d'approche divisée par la distance, donc l'inverse du temps restant à vitesse constante. La moyenne a
    ``MEAN_US`` / 2 de retard sur un objet qui bouge ; l'alerte utilise la distance de l'étape, sans ce retard."""
    trace.t.append(t_us)
    trace.log_disp.append(np.log(o.disp))
    trace.side.append(o.xyz[0] / o.xyz[2])
    while t_us - trace.t[0] > TRACK_US[1]:
        del trace.t[0], trace.log_disp[0], trace.side[0]
    z = o.xyz[2] * o.disp / np.exp(trace.log_disp)               # distances gardées depuis ``TRACK_US[1]``
    recent = bisect_left(trace.t, t_us - MEAN_US)
    o.distance = float(np.mean(z[recent:]))
    if t_us - trace.t[0] >= TRACK_US[0] and len(trace.t) >= 8:
        t = np.array(trace.t) / 1e6
        slope = _slope(t, np.array(trace.log_disp))
        o.ttc = float(1 / slope) if slope > 0 else float("inf")
        if ego is not None and t_us - trace.t[0] >= SPEED_US[0]:
            side = np.array(trace.side)
            v = _ground_speed(slope, _slope(t, side), np.exp(np.mean(np.log(z))), o.distance, np.median(side[recent:]), *ego)
            o.speed = _steady_speed(trace, t_us, v)
    near = o.ttc < TTC_S and o.xyz[2] < RANGE_M                  # faux si ttc est NaN
    trace.run = trace.run + 1 if near else 0
    if near:
        trace.last = t_us
    o.approaching = trace.on = trace.run >= ALERT_STEPS or (trace.on and t_us - trace.last <= HOLD_US)


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    """Pente de ``y`` : médiane de celles de toutes les paires d'étapes."""
    i, j = np.triu_indices(t.size, 1)
    return np.median((y[j] - y[i]) / (t[j] - t[i]))


def _ground_speed(closing: float, turning: float, z_mean: float, z: float, side: float, v: np.ndarray, w: np.ndarray) -> float:
    """Vitesse réelle (m/s) dans le plan de la route : vitesse par rapport à la caméra, plus celle que donne à ce point le mouvement
    de la voiture (vitesse ``v``, rotation ``w``). ``closing``, ``turning`` : pentes de ln(disparité) et de X / Z (``side``) ;
    ``z_mean`` : distance moyenne sur la même durée, ``z`` : distance actuelle."""
    vz = -closing * z_mean                                       # à vitesse constante : pente = - vitesse / distance moyenne
    vx = turning * z_mean + side * vz
    return float(np.hypot(vx + v[0] + w[1] * z, vz + v[2] - w[1] * side * z))


def _steady_speed(trace: Trace, t_us: int, v: float) -> float:
    """Vitesse à afficher : moyenne des dernières mesures, qui ne change que si elle s'éloigne assez de la valeur affichée. Une
    mesure faite sur un suivi plus long pèse plus : la variance d'une pente décroît comme le cube de la durée."""
    trace.speeds = [s for s in trace.speeds if t_us - s[0] <= SPEED_US[1]] + [(t_us, v, float(t_us - trace.t[0]) ** 3)]
    _, values, weights = zip(*trace.speeds)
    mean = float(np.average(values, weights=weights))
    if trace.shown is None or t_us - trace.shown[0] >= SPEED_US[2] and abs(mean - trace.shown[1]) >= SPEED_GAP:
        trace.shown = t_us, mean
    return trace.shown[1]


def _jump(a: float, b: float) -> bool:
    return max(a / b, b / a) > MAX_JUMP


def _iou(a: tuple, b: tuple) -> float:
    """Recouvrement de deux boîtes (x, y, largeur, hauteur)."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h) if w > 0 and h > 0 else 0.0


def _point(cam: Camera, baseline_m: float, u: float, v: float, d: float) -> np.ndarray:
    """Point 3D (m, repère caméra gauche rectifiée) du pixel (u, v) à la disparité d."""
    z = cam.fx * baseline_m / d
    return np.array([(u - cam.cx) * z / cam.fx, (v - cam.cy) * z / cam.fy, z])
