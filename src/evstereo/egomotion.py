"""Mouvement de la voiture mesuré avec les deux caméras événementielles, sans autre capteur.

Toutes les ``PERIOD_US``, des coins de la surface temporelle gauche sont placés en 3D par la stéréo, puis retrouvés dans la
surface gauche ``PAIR_US`` plus tard. Le décor est immobile : le déplacement de ces points donne celui de la voiture (moindres carrés
robustes). Les objets mobiles sont écartés par leurs boîtes, puis par leur désaccord avec les autres points.

Le calcul se fait à côté de la chaîne, dans un fil séparé : une étape n'attend jamais son résultat et utilise le dernier connu.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit

from .io_dsec import HEIGHT, WIDTH, Camera

PAIR_US = 100_000               # écart entre les deux surfaces comparées
PERIOD_US = 400_000             # une mesure toutes les 400 ms : la vitesse d'une voiture change lentement
MAX_AGE_US = 1_000_000          # une mesure plus ancienne n'est plus utilisée
TAU_US = 15_000                 # surface temporelle : plus courte que celle de la stéréo, contours plus nets
CORNERS, CELL = 300, 24         # coins gardés, un au plus par case de 24 × 24 pixels
MIN_DISP = 4.0                  # points trop lointains écartés (px)
MIN_POINTS, MIN_KEPT = 12, 10   # points suivis nécessaires, et points d'accord à moins d'un pixel
SCALES = np.repeat([8.0, 4.0, 2.0, 1.0, 0.7, 0.5], 2)  # px : un point est ignoré au-delà de 4,7 fois l'échelle de l'itération
LK = dict(winSize=(21, 21), criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 10, 0.03))
DECAY = (255 * np.exp(-np.arange(5 * TAU_US) / TAU_US)).astype(np.uint8)  # valeur de la surface selon l'âge (µs)


@njit(nogil=True, cache=True)
def _surface(last, t_ref, decay):
    """Surface temporelle en octets d'après l'instant du dernier événement de chaque pixel (−1 : aucun)."""
    out = np.zeros(last.size, np.uint8)
    for k in range(last.size):
        age = t_ref - last[k]
        if last[k] >= 0 and age < decay.size:
            out[k] = decay[age]
    return out.reshape(HEIGHT, WIDTH)


def corners(img: np.ndarray, boxes: list) -> np.ndarray:
    """Meilleur coin de chaque case hors des boîtes (x, y, largeur, hauteur), puis les ``CORNERS`` plus nets : (n, 2).
    Cherchés à mi-résolution, plus rapide ; le suivi retrouve la précision."""
    score = cv2.cornerMinEigenVal(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 5)
    for x, y, w, h in boxes:
        score[y // 2:(y + h + 1) // 2, x // 2:(x + w + 1) // 2] = 0
    c = CELL // 2
    rows, cols = score.shape[0] // c, score.shape[1] // c
    cells = score[:rows * c, :cols * c].reshape(rows, c, cols, c).transpose(0, 2, 1, 3).reshape(rows * cols, -1)
    best = cells.argmax(1)
    value = cells[np.arange(len(cells)), best]
    k = np.argsort(-value)[:CORNERS]
    k = k[value[k] > 1e-4]
    return np.stack([k % cols * c + best[k] % c, k // cols * c + best[k] // c], 1).astype(np.float32) * 2 + 0.5


def track(a: np.ndarray, b: np.ndarray, p: np.ndarray, levels: int) -> tuple[np.ndarray, np.ndarray]:
    """Points ``p`` de l'image ``a`` retrouvés dans ``b`` (Lucas-Kanade pyramidal), et succès."""
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p[:, None], None, maxLevel=levels, **LK)
    return q[:, 0], ok.ravel() > 0


@njit(nogil=True, cache=True)
def _rotation(w):
    """Matrice de rotation d'un vecteur (rad)."""
    a = np.sqrt((w ** 2).sum())
    k = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    s, c = (np.sin(a) / a, (1 - np.cos(a)) / a ** 2) if a > 1e-9 else (1.0, 0.5)
    return np.eye(3) + s * k + c * (k @ k)


@njit(nogil=True, cache=True)
def _fit(xyz, uv, fx, fy, cx, cy, rot, trans, scales):
    """Rotation et translation qui projettent les points ``xyz`` sur ``uv`` : Gauss-Newton à partir de ``rot``, ``trans``, poids de
    Tukey d'échelle décroissante. Renvoie aussi le nombre de points à moins d'un pixel."""
    kept = 0
    for scale in scales:
        h, g, limit, kept = np.zeros((6, 6)), np.zeros(6), (4.7 * scale) ** 2, 0
        for k in range(len(xyz)):
            x, y, z = xyz[k]
            px = rot[0, 0] * x + rot[0, 1] * y + rot[0, 2] * z + trans[0]
            py = rot[1, 0] * x + rot[1, 1] * y + rot[1, 2] * z + trans[1]
            pz = rot[2, 0] * x + rot[2, 1] * y + rot[2, 2] * z + trans[2]
            if pz < 0.5:
                continue
            a, b = px / pz, py / pz
            ru, rv = fx * a + cx - uv[k, 0], fy * b + cy - uv[k, 1]
            r2 = ru * ru + rv * rv
            if r2 >= limit:
                continue
            kept += r2 < 1
            weight = (1 - r2 / limit) ** 2
            for r, j in ((ru, (-fx * a * b, fx * (1 + a * a), -fx * b, fx / pz, 0.0, -fx * a / pz)),
                         (rv, (-fy * (1 + b * b), fy * a * b, fy * a, 0.0, fy / pz, -fy * b / pz))):
                for m in range(6):
                    g[m] += weight * r * j[m]
                    for n in range(6):
                        h[m, n] += weight * j[m] * j[n]
        for m in range(6):
            h[m, m] += 1e-6
        d = -np.linalg.solve(h, g)
        step = _rotation(d[:3])
        rot, trans = step @ rot, step @ trans + d[3:]
    return rot, trans, kept


def motion_between(cam: Camera, baseline_m: float, left0, right0, left1, boxes: list, start: tuple | None = None) -> tuple | None:
    """Rotation (3, 3) et translation (m) qui amènent un point immobile du repère caméra de l'instant 0 à celui de l'instant 1 ;
    None si trop peu de points s'accordent. ``start`` : mouvement précédent, point de départ de l'ajustement."""
    p = corners(left0, boxes)
    if len(p) < MIN_POINTS:
        return None
    r, ok = track(left0, right0, p, 4)                           # stéréo : même ligne, à gauche du point
    d = p[:, 0] - r[:, 0]
    ok &= (np.abs(p[:, 1] - r[:, 1]) < 1) & (d > MIN_DISP) & (r[:, 0] > 0)
    p, z = p[ok], cam.fx * baseline_m / d[ok]
    if len(p) < MIN_POINTS:
        return None
    q, ok = track(left0, left1, p, 3)
    if ok.sum() < MIN_POINTS:
        return None
    xyz = np.stack([(p[:, 0] - cam.cx) * z / cam.fx, (p[:, 1] - cam.cy) * z / cam.fy, z], 1)
    rot, trans, kept = _fit(xyz[ok].astype(np.float64), q[ok].astype(np.float64), cam.fx, cam.fy, cam.cx, cam.cy,
                            *(start or (np.eye(3), np.zeros(3))), SCALES)
    return (rot, trans) if kept >= MIN_KEPT else None


class EgoMotion:
    """Vitesse et rotation de la caméra gauche. ``background=False`` : calcul sur place, résultat reproductible (mesures, animations)."""

    def __init__(self, cam: Camera, baseline_m: float, background: bool = True):
        self.cam, self.B = cam, baseline_m
        self._worker = ThreadPoolExecutor(1) if background else None
        self._job = None
        self._buffer = np.empty((2, HEIGHT * WIDTH), np.int64)
        self._t0, self._open = None, False                       # début de la mesure en cours ; attend-elle sa seconde surface ?
        self._first = None                                       # instant, surfaces et boîtes du début de la mesure
        self._start = None                                       # dernier mouvement trouvé
        self._found = deque(maxlen=3)                            # (instant, vitesse, rotation) des dernières mesures
        self._now = None                                         # leur médiane, et l'instant de la dernière

    def update(self, t_us: int, last: np.ndarray, boxes: list) -> None:
        """À appeler après chaque étape. ``last`` (2, H·W) : instant du dernier événement de chaque pixel rectifié ; ``boxes`` :
        objets mobiles de l'étape. La plupart du temps, rien à faire."""
        age = t_us - self._t0 if self._t0 is not None else -1
        begin = not 0 <= age < PERIOD_US
        if not begin and not (self._open and age >= PAIR_US) or self._job is not None and not self._job.done():
            return
        if self._job is not None:
            self._job.result()                                   # signale une erreur du fil
        views = 2 if begin else 1                                # seconde surface : la vue gauche suffit
        np.copyto(self._buffer[:views], last[:views])
        self._open = begin
        if begin:
            self._t0 = t_us
        task = (self._begin, t_us, boxes) if begin else (self._end, t_us)
        if self._worker is None:
            task[0](*task[1:])
        else:
            self._job = self._worker.submit(*task)

    def velocity(self, t_us: int) -> tuple | None:
        """Vitesse (m/s) et rotation (rad/s) de la caméra dans son repère, médiane des dernières mesures ; None si la dernière est
        trop ancienne."""
        now = self._now
        return now[1:] if now is not None and 0 <= t_us - now[0] <= MAX_AGE_US else None

    def _begin(self, t_us: int, boxes: list) -> None:
        self._first = (t_us, *(_surface(self._buffer[v], t_us, DECAY) for v in (0, 1)), boxes)

    def _end(self, t_us: int) -> None:
        t0, left, right, boxes = self._first
        if t_us - t0 > 2 * PAIR_US:                              # étapes manquantes
            return
        self._start = motion_between(self.cam, self.B, left, right, _surface(self._buffer[0], t_us, DECAY), boxes, self._start)
        if self._start is None:
            return
        (rot, trans), dt = self._start, (t_us - t0) / 1e6
        self._found.append((t_us, -rot.T @ trans / dt, -cv2.Rodrigues(rot)[0].ravel() / dt))
        recent = [m for m in self._found if 0 <= t_us - m[0] <= MAX_AGE_US]
        self._now = (t_us, np.median([m[1] for m in recent], 0), np.median([m[2] for m in recent], 0))
