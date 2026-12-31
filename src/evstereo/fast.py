"""Chaîne mesurée : mêmes sorties que ``learned.LearnedStereoPipeline``, calculées directement sur les événements bruts.

Trois économies, sans effet sur le résultat :

- **rectification lue dans des tables** : chaque pixel brut connaît d'avance sa case de la grille du réseau et son pixel
  rectifié ; les événements ne sont plus recopiés ;
- **chaque événement lu une seule fois** : les tranches d'une grille sont espacées de ``STEP_US`` = 12,5 ms ; une étape
  faite 12,5 ms après la précédente ne lit que les nouveaux événements et garde les votes des trois segments d'avant, ainsi
  que le dernier événement de chaque pixel (pixels actifs, stéréo). Tout autre écart reste permis ;
- **un seul regroupement des pixels mobiles**, dans la boîte qui les contient, utilisé pour le pic de probabilité, la
  taille, la stéréo et la position 3D.

Deux différences : la carte de disparité ne couvre que les groupes assez grands pour être des objets, et la vitesse des objets
n'est calculée qu'ici.

S'y ajoutent trois protections : événements invalides refusés (``check_events``), caméra absente signalée
(``camera_status``), pixels chauds ignorés sur demande (``hot_pixels``, ``FastPipeline.ignore_pixels``).
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from numba import njit, prange
from scipy.special import expit

from .detection import make_object
from .egomotion import EgoMotion
from .io_dsec import HEIGHT, WIDTH, Camera, Events
from .learned import (ACTIVE_US, BINS, HISTORY_TOL_US, HISTORY_US, ROWS, W2, WIN_US, LearnedConfig, LearnedResult,
                      LearnedStereoPipeline)

STEP_US = WIN_US // (BINS - 1)           # pas de la chaîne (µs) : écart entre deux tranches d'une grille


def lookup_tables(rmap: np.ndarray, row0: int) -> tuple[np.ndarray, np.ndarray]:
    """Par pixel brut (ligne · 640 + colonne) : case de la grille du réseau, et pixel rectifié entier ; −1 si le pixel
    sort de l'image rectifiée (ou, pour la grille, des lignes lues par le réseau)."""
    x, y = rmap[..., 0], rmap[..., 1]
    ok = (x >= 0) & (x <= WIDTH - 1) & (y >= 0) & (y <= HEIGHT - 1)
    x, y = np.where(ok, x, 0), np.where(ok, y, 0)
    i, j = (y * np.float32(0.5)).astype(np.int32) - row0, np.minimum((x * np.float32(0.5)).astype(np.int32), W2 - 1)
    cell = np.where(ok & (y < ROWS) & (i >= 0), i * W2 + j, -1)
    pixel = np.where(ok, np.rint(y).astype(np.int32) * WIDTH + np.rint(x).astype(np.int32), -1)
    return cell.astype(np.int32).ravel(), pixel.astype(np.int32).ravel()


def check_events(ev: Events, t_ref: int) -> None:
    """Refuse les événements datés de ``t_ref`` ou après, ou non triés (contrôle sur 64 instants répartis)."""
    if not len(ev):
        return
    t = ev.t[np.linspace(0, len(ev) - 1, 64).astype(np.int64)]
    if t[-1] >= t_ref or (t[1:] < t[:-1]).any():
        raise ValueError("événements non triés, ou pas tous antérieurs à l'instant de l'étape")


def camera_status(n_left: int, n_right: int, ratio: float = 0.1) -> str:
    """État des caméras d'après leurs nombres d'événements sur les 10 dernières ms. Une vue est absente si elle en a moins de
    ``ratio`` fois l'autre ; sur 11 séquences de DSEC hors test, ce rapport ne descend jamais sous 0,42."""
    if max(n_left, n_right) == 0:
        return "aucun événement"
    return "gauche absente" if n_left < ratio * n_right else "droite absente" if n_right < ratio * n_left else "ok"


def hot_pixels(ev: Events, ratio: float = 10.0) -> np.ndarray:
    """Pixels chauds (H, W) d'une vue, d'après environ une seconde d'événements bruts : plus de ``ratio`` fois la médiane de
    leurs 25 voisins. Sur 8 séquences de DSEC, au plus 34 pixels par vue."""
    n = np.bincount(ev.y.astype(np.int64) * WIDTH + ev.x, minlength=HEIGHT * WIDTH).reshape(HEIGHT, WIDTH)
    return n > ratio * (cv2.medianBlur(np.minimum(n, 65535).astype(np.uint16), 5).astype(np.int64) + 5)


@njit(parallel=True, cache=True)
def _read_segment(xl, yl, tl, pl, cell_l, pixel_l, xr, yr, tr, pr, cell_r, pixel_r, t0, votes, last):
    """Lit les événements d'un segment [t0, t0 + ``STEP_US``[ en quatre tâches parallèles : pour chaque vue, les votes et les
    derniers instants. ``votes`` (2, cases, 2), remis à zéro : votes aux tranches de début et de fin du segment, entiers en
    1/``WIN_US`` ; ``last`` (2, H·W) : instant du dernier événement de chaque pixel rectifié. Renvoie le nombre d'événements hors
    du capteur."""
    out_of_range = 0
    for task in prange(4):
        v = task % 2
        x, y, t, p, cell, pixel = (xl, yl, tl, pl, cell_l, pixel_l) if v == 0 else (xr, yr, tr, pr, cell_r, pixel_r)
        if task >= 2:
            seen = last[v]
            for e in range(len(x)):
                if x[e] >= WIDTH or y[e] >= HEIGHT:
                    out_of_range += 1
                    continue
                a = pixel[np.int64(y[e]) * WIDTH + x[e]]
                if a >= 0:
                    seen[a] = t[e]
        else:
            vol = votes[v]
            vol[:] = 0
            for e in range(len(x)):
                if x[e] >= WIDTH or y[e] >= HEIGHT:
                    continue
                a = cell[np.int64(y[e]) * WIDTH + x[e]]
                if a >= 0:
                    r = np.int32(t[e] - t0) * np.int32(BINS - 1)            # part de la tranche de fin
                    sign = np.int32(2) * np.int32(p[e] > 0) - np.int32(1)
                    vol[a, 0] += sign * (np.int32(WIN_US) - r)
                    vol[a, 1] += sign * r
    return out_of_range


@njit(parallel=True, cache=True)
def _sum_votes(s0, s1, s2, s3, out):
    """Grilles (2 vues, 5 tranches, lignes, colonnes) à partir des votes de quatre segments : même calcul que ``learned.voxel``."""
    seg, (h, w) = (s0, s1, s2, s3), out.shape[2:]
    for line in prange(2 * h):
        v, i = line // h, line % h
        for j in range(w):
            a = i * w + j
            for b in range(BINS):                                           # fin du segment b − 1, début du segment b
                n = (seg[b - 1][v, a, 1] if b > 0 else 0) + (seg[b][v, a, 0] if b < BINS - 1 else 0)
                out[v, b, i, j] = 0.0 if n == 0 else np.log1p(n / WIN_US) if n > 0 else -np.log1p(-n / WIN_US)


@njit(cache=True)
def _moving_pixels(prob, threshold, last, t0, row0):
    """Pixels actifs (dernier événement à ``t0`` ou après) dont la probabilité dépasse le seuil, et boîte qui les contient
    (y1 < 0 : aucun) ; seules les lignes lues par le réseau, à partir de ``row0``, sont parcourues."""
    moving = np.zeros((HEIGHT, WIDTH), np.uint8)
    y0, y1, x0, x1 = HEIGHT, -1, WIDTH, -1
    for i in range(row0, ROWS):
        for j in range(WIDTH):
            if prob[i, j] > threshold and last[i * WIDTH + j] >= t0:
                moving[i, j] = 1
                y0, y1, x0, x1 = min(y0, i), max(y1, i), min(x0, j), max(x1, j)
    return moving, y0, y1, x0, x1


@njit(parallel=True, cache=True)
def _surfaces(last, region, t1, tau, top, left, out):
    """Surfaces temporelles des deux vues, en octets, sur les seuls pixels de ``region`` (mêmes valeurs que
    ``stereo._ts_u8_region``). ``out`` porte déjà la marge vide (``top``, ``left``)."""
    for line in prange(2 * HEIGHT):
        v, i = line // HEIGHT, line % HEIGHT
        for j in range(WIDTH):
            if region[i, j]:
                t = last[v, i * WIDTH + j]
                if t >= t1 - tau:
                    out[v, i + top, j + left] = np.uint8(np.float32(np.exp(-(t1 - np.float64(t)) / tau)) * np.float32(255))
                else:
                    out[v, i + top, j + left] = 0


def _slice(ev: Events, t0: int, t1: int | None = None) -> tuple:
    """(x, y, t, p) des événements de [t0, t1[, sans copie."""
    i = int(np.searchsorted(ev.t, t0))
    j = None if t1 is None else int(np.searchsorted(ev.t, t1))
    return ev.x[i:j], ev.y[i:j], ev.t[i:j], ev.p[i:j]


class FastPipeline(LearnedStereoPipeline):
    """``maps`` : cartes de rectification (« left », « right »). Réseau à deux caméras (15 canaux), exécuté par OpenVINO.
    ``background`` : mouvement de la voiture calculé dans un fil séparé (``egomotion.EgoMotion``) ; ``False`` : sur place."""

    def __init__(self, model_path, maps: dict, cam: Camera, baseline_m: float, cfg: LearnedConfig | None = None,
                 background: bool = True, **options):
        super().__init__(model_path, cam, baseline_m, cfg, engine="openvino", **options)
        if self.cin != 15:
            raise ValueError("FastPipeline : réseau à deux caméras (15 canaux) attendu")
        c = self.cfg
        self._left, self._right = (lookup_tables(maps[s], c.row0) for s in ("left", "right"))
        self._votes = [np.zeros((2, self._nr * W2, 2), np.int32) for _ in range(BINS - 1)]     # segments, du plus ancien au plus récent
        self._last = np.zeros((2, HEIGHT * WIDTH), np.int64)     # dernier événement de chaque pixel (µs)
        self._t = None                                           # fin du dernier segment lu ; None : tout relire
        self._prob = np.zeros((HEIGHT, WIDTH), np.float32)
        self._kernel = np.ones((c.dilate_px, c.dilate_px), np.uint8)
        self._bm = cv2.StereoBM_create(numDisparities=c.d_max, blockSize=c.bm_block)
        self._bm.setUniquenessRatio(0); self._bm.setTextureThreshold(0); self._bm.setSpeckleWindowSize(0)
        self.ego = EgoMotion(cam, baseline_m, background)
        self._pad = c.bm_block // 2 + 5                          # marges de ``match_bm_strips`` : ``pad``, et ``gap`` à gauche
        self._gap = c.d_max + self._pad
        self._ts = np.zeros((2, HEIGHT + 2 * self._pad, WIDTH + self._gap + self._pad), np.uint8)

    def ignore_pixels(self, left: np.ndarray, right: np.ndarray) -> None:
        """Pixels bruts (H, W) à ignorer dans chaque vue, par exemple ceux de ``hot_pixels`` : retirés des tables, sans coût."""
        for tables, bad in ((self._left, left), (self._right, right)):
            for table in tables:
                table[bad.ravel()] = -1
        self._t = None

    def step(self, left: Events, right: Events, t_ref: int) -> LearnedResult:
        """Événements bruts (non rectifiés) des deux caméras, avant ``t_ref`` : 50 ms à droite ; à gauche 50 ms, ou
        150 ms tant qu'aucune étape d'il y a 100 ms (± 25 ms) n'est gardée. Seuls ceux arrivés depuis l'étape précédente sont lus
        si elle date de ``STEP_US``, ou de deux ou trois fois ce pas. ``prob`` est réutilisée à l'étape suivante. Droite absente
        (``status``) : le réseau lit la vue gauche à sa place, et les objets sont rendus sans distance (NaN)."""
        T, tic = {}, time.perf_counter()
        x, nr, r0 = self._x[0], self._nr, self.cfg.row0
        check_events(left, t_ref)
        check_events(right, t_ref)
        status = camera_status(*(len(_slice(e, t_ref - ACTIVE_US)[0]) for e in (left, right)))
        old = self._past_grid(t_ref, HISTORY_TOL_US)
        if old is None:                                          # avant la grille de l'étape : les segments se lisent dans l'ordre
            old = self._both_grids(left, right, t_ref - HISTORY_US)[0]
        g = self._both_grids(left, right, t_ref)
        if status == "droite absente":
            g[1] = g[0]
        x[:5, :nr], x[5:10, :nr], x[10:, :nr] = g[0], old, g[1]
        self._remember(t_ref, g[0])
        T["grilles"] = 1000 * (time.perf_counter() - tic)
        tic = time.perf_counter()
        p = expit(self._ov.infer({0: self._x}, share_inputs=True, share_outputs=True)[self._ov_out][0, 0, :nr])
        cv2.resize(p, (WIDTH, ROWS - 2 * r0), dst=self._prob[2 * r0:ROWS], interpolation=cv2.INTER_LINEAR)
        T["reseau"] = 1000 * (time.perf_counter() - tic)
        tic = time.perf_counter()
        moving, disp, objects = self._objects(t_ref, status != "droite absente")
        self._steady(t_ref, objects, self.ego.velocity(t_ref))
        if status == "ok":
            self.ego.update(t_ref, self._last, [o.box for o in objects])
        T["stereo_objets"] = 1000 * (time.perf_counter() - tic)
        return LearnedResult(moving, disp, objects, T, self._prob, status)

    def _both_grids(self, left: Events, right: Events, t_ref: int) -> np.ndarray:
        """Grilles gauche et droite des 50 ms avant ``t_ref`` ; met à jour ``_last``. Ne lit que les segments manquants."""
        n, rest = divmod(t_ref - self._t, STEP_US) if self._t is not None else (0, 0)
        if rest or not 1 <= n < BINS - 1:                        # première étape, autre écart ou horloge qui recule
            n = BINS - 1
            self._last.fill(-1)
        self._t = None                                           # si une erreur survient, la prochaine étape relit tout
        for t0 in range(int(t_ref) - n * STEP_US, int(t_ref), STEP_US):
            self._votes.append(self._votes.pop(0))
            if _read_segment(*_slice(left, t0, t0 + STEP_US), *self._left, *_slice(right, t0, t0 + STEP_US), *self._right,
                             t0, self._votes[-1], self._last):
                raise ValueError(f"événement hors du capteur ({WIDTH} × {HEIGHT})")
        self._t = int(t_ref)
        out = np.empty((2, BINS, self._nr, W2), np.float32)
        _sum_votes(*self._votes, out)
        return out

    def _objects(self, t_ref: int, stereo: bool = True) -> tuple:
        """Masque des pixels mobiles, puis pour chaque groupe : pic de probabilité, taille, disparité, position."""
        c, prob = self.cfg, self._prob
        disp, objects = np.zeros((HEIGHT, WIDTH), np.float32), []
        mov, y0, y1, x0, x1 = _moving_pixels(prob, np.float32(c.threshold), self._last[0], t_ref - ACTIVE_US, 2 * c.row0)
        if y1 < 0:
            return mov > 0, disp, objects
        m = c.dilate_px
        y0, x0 = max(y0 - m, 0), max(x0 - m, 0)
        zone = np.s_[y0:y1 + m + 1, x0:x1 + m + 1]               # boîte des pixels mobiles, marge de la dilatation comprise
        kept, pz = mov[zone] > 0, prob[zone]
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mov[zone], self._kernel), connectivity=8)
        groups = []                                              # (x, y, largeur, hauteur, pixels) des futurs objets
        for i in range(1, n):
            x, y, w, h = (int(v) for v in st[i, :4])
            win = np.s_[y:y + h, x:x + w]
            mc = (lab[win] == i) & kept[win]
            if float(pz[win][mc].max()) < c.min_peak:
                kept[win] &= ~mc
            elif mc.sum() >= c.min_px:
                groups.append((x + x0, y + y0, w, h, mc))
        moving = np.zeros((HEIGHT, WIDTH), bool)
        moving[zone] = kept
        if not stereo:
            return moving, disp, [make_object((x, y, w, h), mc, disp[y:y + h, x:x + w][mc], (HEIGHT, WIDTH), self.cam, self.B, 0,
                                              None, 0.0, c.d_max) for x, y, w, h, mc in groups]
        if not groups:
            return moving, disp, objects

        pad, gap, ts = self._pad, self._gap, self._ts
        region = np.zeros((HEIGHT, WIDTH), np.bool_)
        for x, y, w, h, _ in groups:
            region[max(0, y - pad):y + h + pad, max(0, x - gap):x + w + pad] = True
        _surfaces(self._last, region, float(t_ref), float(c.stereo_us), pad, gap, ts)
        for x, y, w, h, mc in groups:
            strip = np.s_[y:y + h + 2 * pad, x:x + gap + w + pad]     # repère de l'image complétée
            d = np.zeros((h, w), np.float32)
            if ts[1][strip].any():                                    # vue droite vide : aucune distance
                d = self._bm.compute(ts[0][strip], ts[1][strip])[pad:pad + h, gap:gap + w].astype(np.float32) / 16
                d[(d > np.arange(x, x + w)) | ~mc] = 0
                d = np.maximum(d, 0)
            sl = np.s_[y:y + h, x:x + w]
            disp[sl] = np.maximum(disp[sl], d)
            o = make_object((x, y, w, h), mc, d[mc], (HEIGHT, WIDTH), self.cam, self.B, c.min_disp, c.max_height_m,
                            c.min_obj_disp, c.d_max, c.size_m)
            if o is not None:
                objects.append(o)
        for x, y, w, h, _ in groups:
            ts[:, y:y + h + 2 * pad, x:x + gap + w + pad] = 0
        return moving, disp, objects
