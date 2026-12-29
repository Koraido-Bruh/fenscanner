# Сгенерировано из chess_fen_scanner.py: поиск доски, распознавание, Tracker, Engine (без Qt/Windows)
from __future__ import annotations
import html, json, math, os, sys, threading, time
from dataclasses import dataclass, field, replace
from pathlib import Path
import chess, cv2, numpy as np
import fen_license as lic
from collections import defaultdict
C = defaultdict(lambda: "#888888")  # цвета Qt-интерфейса, нужны только moves_html
APP_NAME = "FEN Scanner"
APP_DIR = Path.home() / ".fen_scanner"
TEMPLATES_FILE = APP_DIR / "templates.npz"

# ═══════════════════════════════════════════════════════════════════════════
#  1. ПОИСК ДОСКИ НА КАРТИНКЕ
#     Доска — это решётка 8×8 с чередующимися цветами. Во всех 49 внутренних
#     углах клеток «шахматный» перепад яркости имеет чередующийся знак. Ищем
#     положение и размер решётки, где сумма этих откликов максимальна.
# ═══════════════════════════════════════════════════════════════════════════

MIN_CELL_PX = 28     # самая маленькая клетка, которую ищем (в пикселях экрана)
MIN_SCORE = 18.0     # минимальный средний отклик (≈ 2 × перепад яркости светлой/тёмной клетки)


@dataclass
class BoardGeom:
    x: float          # левый край доски
    y: float          # верхний край доски
    cw: float         # ширина клетки
    ch: float         # высота клетки
    score: float
    sign: float = 1.0
    mon: int = 0


def checker_response(S: np.ndarray, k: int):
    """Отклик «шахматного» ядра 2×2 из окон k×k в каждом углу. Индекс (iy, ix) ↔ угол (iy+k, ix+k)."""
    H, W = S.shape[0] - 1, S.shape[1] - 1
    ny, nx = H - 2 * k + 1, W - 2 * k + 1
    if ny <= 0 or nx <= 0:
        return None

    def box(a, a2):
        b, b2 = a + k, a2 + k
        return (S[b:b + ny, b2:b2 + nx] - S[a:a + ny, b2:b2 + nx]
                - S[b:b + ny, a2:a2 + nx] + S[a:a + ny, a2:a2 + nx])

    r = box(0, 0) + box(k, k) - box(0, k) - box(k, 0)
    return (r / float(k * k)).astype(np.float32)


def lattice_map(R: np.ndarray, s: int):
    """Для каждого положения левого верхнего угла доски — сумма знакочередующихся откликов в 49 узлах."""
    ny, nx = R.shape
    my, mx = ny - 7 * s, nx - 7 * s
    if my <= 0 or mx <= 0:
        return None
    acc = np.zeros((my, mx), np.float32)
    for i in range(1, 8):
        for j in range(1, 8):
            part = R[i * s:i * s + my, j * s:j * s + mx]
            if (i + j) % 2 == 0:
                acc += part
            else:
                acc -= part
    return acc


def _fit_line(idx: np.ndarray, pos: np.ndarray):
    """Устойчивая подгонка pos = a*idx + b. Возвращает (a, b, rms)."""
    A = np.stack([idx.astype(np.float64), np.ones(len(idx))], 1)
    sol, *_ = np.linalg.lstsq(A, pos, rcond=None)
    for _ in range(2):
        res = pos - A @ sol
        lim = max(1.0, 3.0 * float(np.median(np.abs(res))) + 0.5)
        keep = np.abs(res) <= lim
        if keep.sum() < 8 or keep.all():
            break
        sol, *_ = np.linalg.lstsq(A[keep], pos[keep], rcond=None)
    res = pos - A @ sol
    return float(sol[0]), float(sol[1]), float(np.sqrt(np.mean(res ** 2)))


def refine_board(gray: np.ndarray, g0: BoardGeom, search: int | None = None) -> BoardGeom | None:
    """Уточняет геометрию доски по полному разрешению: находит все 49 углов и подгоняет решётку."""
    H, W = gray.shape
    k = max(2, int(round(0.32 * min(g0.cw, g0.ch))))
    if search is None:
        search = max(3, int(g0.cw * 0.06))
    margin = k + search + 3
    x1, y1 = max(0, int(g0.x - margin)), max(0, int(g0.y - margin))
    x2, y2 = min(W, int(math.ceil(g0.x + 8 * g0.cw + margin))), min(H, int(math.ceil(g0.y + 8 * g0.ch + margin)))
    if x2 - x1 < 8 * k or y2 - y1 < 8 * k:
        return None
    S = cv2.integral(gray[y1:y2, x1:x2], sdepth=cv2.CV_64F)
    R = checker_response(S, k)
    if R is None:
        return None
    ny, nx = R.shape
    ii, jj, xs, ys, vs = [], [], [], [], []
    for i in range(1, 8):
        for j in range(1, 8):
            cx = int(round(g0.x + j * g0.cw - x1 - k))
            cy = int(round(g0.y + i * g0.ch - y1 - k))
            xa, xb = max(0, cx - search), min(nx, cx + search + 1)
            ya, yb = max(0, cy - search), min(ny, cy + search + 1)
            if xa >= xb or ya >= yb:
                return None
            sgn = g0.sign * (1.0 if (i + j) % 2 == 0 else -1.0)
            win = R[ya:yb, xa:xb] * sgn
            wy, wx = divmod(int(np.argmax(win)), win.shape[1])
            ii.append(i)
            jj.append(j)
            xs.append(xa + wx + k + x1)
            ys.append(ya + wy + k + y1)
            vs.append(float(win[wy, wx]))
    I, J = np.array(ii), np.array(jj)
    cw, X0, rx = _fit_line(J, np.array(xs, np.float64))
    ch, Y0, ry = _fit_line(I, np.array(ys, np.float64))
    score = float(np.mean(vs))
    good = float(np.mean(np.array(vs) > 0.35 * max(score, 1e-6)))
    if score < MIN_SCORE or good < 0.7:
        return None
    if rx > max(2.0, 0.05 * cw) or ry > max(2.0, 0.05 * ch) or not (0.9 < cw / ch < 1.1):
        return None
    if X0 < -2 or Y0 < -2 or X0 + 8 * cw > W + 2 or Y0 + 8 * ch > H + 2:
        return None
    return BoardGeom(X0, Y0, cw, ch, score, g0.sign, g0.mon)


def find_board(gray: np.ndarray) -> BoardGeom | None:
    """Полный поиск доски по всему кадру (дорогая операция — делаем только когда доска потеряна)."""
    H, W = gray.shape
    d = max(1, math.ceil(max(H, W) / 720))
    small = cv2.resize(gray, (W // d, H // d), interpolation=cv2.INTER_AREA) if d > 1 else gray
    h, w = small.shape
    S = cv2.integral(small, sdepth=cv2.CV_64F)
    s, s_max = max(5, int(MIN_CELL_PX / d)), min(h, w) // 8
    cands = []
    while s <= s_max:
        k = max(2, int(round(0.32 * s)))
        R = checker_response(S, k)
        acc = lattice_map(R, s) if R is not None else None
        if acc is not None:
            a = np.abs(acc)
            iy, ix = np.unravel_index(int(np.argmax(a)), a.shape)
            cands.append((float(a[iy, ix]) / 49.0, s, ix + k, iy + k, math.copysign(1.0, float(acc[iy, ix]))))
        s = max(s + 1, int(round(s * 1.03)))
    cands.sort(reverse=True)
    tried = []
    for sc, s, x0, y0, sign in cands[:6]:
        if sc < MIN_SCORE * 0.7:
            break
        if any(abs(s - t[0]) <= 0.15 * s and abs(x0 - t[1]) <= 2 * s and abs(y0 - t[2]) <= 2 * s for t in tried):
            continue
        tried.append((s, x0, y0))
        g = refine_board(gray, BoardGeom(x0 * d, y0 * d, s * d, s * d, sc, sign), search=d + 3)
        if g is not None:
            return g
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  2. РАСПОЗНАВАНИЕ ФИГУР
#     Для каждой клетки строим силуэт (контуры → заливка), по нему определяем
#     тип фигуры (сравнение с эталонами), а цвет — по яркости «тела» фигуры.
# ═══════════════════════════════════════════════════════════════════════════

SQ = 64              # размер клетки после нормализации
INSET = 0.03         # отступ от границы клетки, чтобы не ловить соседей
K3 = np.ones((3, 3), np.uint8)
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))




def fill_holes(m: np.ndarray) -> np.ndarray:
    p = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = p.copy()
    cv2.floodFill(ff, np.zeros((p.shape[0] + 2, p.shape[1] + 2), np.uint8), (0, 0), 255)
    return cv2.bitwise_or(p, cv2.bitwise_not(ff))[1:-1, 1:-1]


def _frame_zero(m: np.ndarray, n: int = 2):
    m[:n, :] = 0
    m[-n:, :] = 0
    m[:, :n] = 0
    m[:, -n:] = 0


def _silhouette_edges(img: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = cv2.Canny(g, 30, 90)
    _frame_zero(e)
    return fill_holes(cv2.dilate(e, K3))


def _silhouette_diff(img: np.ndarray) -> np.ndarray:
    ring = np.concatenate([img[:3].reshape(-1, 3), img[-3:].reshape(-1, 3),
                           img[:, :3].reshape(-1, 3), img[:, -3:].reshape(-1, 3)])
    bg = np.median(ring, axis=0).astype(np.int16)
    diff = np.abs(img.astype(np.int16) - bg).max(axis=2)
    m = ((diff > 45) * 255).astype(np.uint8)
    _frame_zero(m)
    return fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, K3, iterations=2))


def _piece_component(m: np.ndarray):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = (int(v) for v in st[i])
    if not (0.10 * SQ * SQ <= a <= 0.80 * SQ * SQ and h >= 0.40 * SQ and w >= 0.22 * SQ):
        return None
    return ((lab == i) * 255).astype(np.uint8)


@dataclass
class Feat:
    vec: np.ndarray
    ar: float
    hh: float


@dataclass
class Sq:
    """Одна занятая клетка: силуэт фигуры, яркость тела и признаки формы."""
    mask: np.ndarray
    lum: float
    feat: Feat


def hh_reference(infos: list) -> float:
    """Высота самых высоких фигур на доске — масштаб, относительно которого сравниваем высоту остальных."""
    hs = sorted((i.feat.hh for i in infos if i is not None), reverse=True)
    return float(np.mean(hs[:3])) if hs else 0.9


def make_feat(mask: np.ndarray) -> Feat:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    v = cv2.resize(mask[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    v -= v.mean()
    n = float(np.linalg.norm(v))
    return Feat(v / (n if n > 0 else 1.0), (x1 - x0) / (y1 - y0), (y1 - y0) / mask.shape[0])


def analyze_square(img: np.ndarray) -> Sq | None:
    """img — клетка SQ×SQ (BGR). None, если клетка пуста."""
    mask = _piece_component(_silhouette_edges(img))
    if mask is None:
        mask = _piece_component(_silhouette_diff(img))
    if mask is None:
        return None
    # Яркость «тела»: тонкие штрихи (контуры у белых, блики у чёрных) убираем медианным фильтром
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    core = cv2.erode(mask, K5)
    sel = core > 0 if core.any() else mask > 0
    return Sq(mask, float(np.mean(gray[sel])), make_feat(mask))


def prep_cell(cell: np.ndarray) -> np.ndarray:
    h, w = cell.shape[:2]
    dy, dx = int(round(h * INSET)), int(round(w * INSET))
    return cv2.resize(cell[dy:h - dy, dx:w - dx], (SQ, SQ), interpolation=cv2.INTER_AREA)


def square_crop(frame: np.ndarray, g: BoardGeom, r: int, c: int) -> np.ndarray:
    H, W = frame.shape[:2]
    x1, x2 = g.x + (c + INSET) * g.cw, g.x + (c + 1 - INSET) * g.cw
    y1, y2 = g.y + (r + INSET) * g.ch, g.y + (r + 1 - INSET) * g.ch
    xi1, xi2 = max(0, int(round(x1))), min(W, int(round(x2)))
    yi1, yi2 = max(0, int(round(y1))), min(H, int(round(y2)))
    if xi2 - xi1 < 4 or yi2 - yi1 < 4:
        return np.zeros((SQ, SQ, 3), np.uint8)
    return cv2.resize(frame[yi1:yi2, xi1:xi2], (SQ, SQ), interpolation=cv2.INTER_AREA)


class Library:
    """База эталонов: встроенный набор + то, чему программа обучилась на вашей доске."""
    BONUS = {"builtin": 0.0, "learned": 0.04, "user": 0.08}
    MAX_SAVED = 600

    def __init__(self):
        self.items: list[dict] = []
        self._dirty = True
        self.V = self.AR = self.HH = self.B = None

    # ── наполнение ────────────────────────────────────────────────────────
    def add(self, t: str, mask: np.ndarray, lum: float, white: bool, src: str, hh_ref: float | None = None):
        feat = make_feat(mask)
        self.items.append(dict(t=t.lower(), mask=mask, lum=float(lum), white=bool(white), src=src, feat=feat,
                               hhr=feat.hh / (hh_ref or 0.9)))
        self._dirty = True

    def load_builtin(self):
        data = np.load(Path(__file__).with_name("builtin.npz"))
        for bg in ("light", "dark"):
            found = [(s, analyze_square(prep_cell(data[f"{bg}_{i}"]))) for i, s in enumerate("PNBRQKpnbrqk")]
            found = [(s, q) for s, q in found if q is not None]
            ref = hh_reference([q for _, q in found])
            for s, q in found:
                self.add(s, q.mask, q.lum, s.isupper(), "builtin", ref)

    def load_saved(self):
        try:
            data = np.load(TEMPLATES_FILE, allow_pickle=False)
            hhr = data["hhr"] if "hhr" in data.files else [None] * len(data["t"])
            for t, m, lum, w, src, h in zip(data["t"], data["m"], data["lum"], data["w"], data["src"], hhr):
                self.add(str(t), m, float(lum), bool(w), str(src), (make_feat(m).hh / float(h)) if h else None)
        except Exception:
            pass

    def save(self):
        try:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            keep = [it for it in self.items if it["src"] != "builtin"][-self.MAX_SAVED:]
            np.savez_compressed(
                TEMPLATES_FILE,
                t=np.array([it["t"] for it in keep], dtype="<U1"),
                m=np.array([it["mask"] for it in keep], dtype=np.uint8).reshape(-1, SQ, SQ),
                lum=np.array([it["lum"] for it in keep], dtype=np.float32),
                w=np.array([it["white"] for it in keep], dtype=np.int8),
                src=np.array([it["src"] for it in keep], dtype="<U16"),
                hhr=np.array([it["hhr"] for it in keep], dtype=np.float32))
        except Exception:
            pass

    def forget_learned(self):
        self.items = [it for it in self.items if it["src"] == "builtin"]
        self._dirty = True
        try:
            TEMPLATES_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    # ── распознавание ─────────────────────────────────────────────────────
    def _prep(self):
        if not self._dirty:
            return
        self.V = np.stack([it["feat"].vec for it in self.items]).astype(np.float32)
        self.AR = np.array([it["feat"].ar for it in self.items], np.float32)
        self.HH = np.array([it["hhr"] for it in self.items], np.float32)
        self.B = np.array([self.BONUS.get(it["src"], 0.04) for it in self.items], np.float32)
        self.T = np.array([it["t"] for it in self.items])
        self.L = np.array([it["src"] != "builtin" for it in self.items])
        self.W = np.array([it["white"] for it in self.items])
        self.LUM = np.array([it["lum"] for it in self.items], np.float32)
        self._dirty = False

    def classify(self, f: Feat, lum: float, hh_ref: float = 0.9):
        """→ (тип 'pnbrqk', белая ли фигура, уверенность 0..1).

        Тип — по форме силуэта. Цвет — по яркости тела: если программа уже обучалась на этом наборе фигур,
        берём цвет ближайшего по яркости образца того же типа, иначе — общий порог.
        """
        self._prep()
        corr = self.V @ f.vec
        score = corr - 0.30 * np.abs(np.log(f.ar / self.AR)) - 2.0 * np.abs(f.hh / hh_ref - self.HH) + self.B
        i = int(np.argmax(score))
        t = self.T[i]
        same = np.nonzero((self.T == t) & self.L)[0]               # обученные образцы этого типа
        if len(same) >= 2:
            best = same[np.argsort(-score[same])[:12]]
            if self.W[best].any() and (~self.W[best]).any():
                j = best[int(np.argmin(np.abs(self.LUM[best] - lum)))]
                return t, bool(self.W[j]), float(corr[i])
        return t, lum > 110.0, float(corr[i])


def start_expectation(infos: list):
    """Если на доске начальная позиция — вернёт {индекс клетки: ожидаемая фигура}, иначе None."""
    if any(infos[i] is None for i in list(range(16)) + list(range(48, 64))):
        return None
    if any(infos[i] is not None for i in range(16, 48)):
        return None
    top, bot = [infos[i].lum for i in range(16)], [infos[i].lum for i in range(48, 64)]
    mt, mb = float(np.mean(top)), float(np.mean(bot))
    if abs(mt - mb) < 40:
        return None
    white_bottom = mb > mt
    mid = 0.5 * (mt + mb)
    wrong = sum((v > mid) == white_bottom for v in top) + sum((v > mid) != white_bottom for v in bot)
    if wrong > 4:                      # верхние два ряда — одного цвета, нижние — другого
        return None
    bw, bb = "RNBQKBNR", "rnbqkbnr"
    rows = ({0: bb, 1: "p" * 8, 6: "P" * 8, 7: bw} if white_bottom
            else {0: bw[::-1], 1: "P" * 8, 6: "p" * 8, 7: bb[::-1]})
    return {r * 8 + c: rows[r][c] for r in rows for c in range(8)}


def ring_bg(img: np.ndarray) -> np.ndarray:
    """Цвет фона по рамке клетки (3 px): фигуры рамки не касаются."""
    ring = np.concatenate([img[:3].reshape(-1, 3), img[-3:].reshape(-1, 3),
                           img[:, :3].reshape(-1, 3), img[:, -3:].reshape(-1, 3)])
    return np.median(ring, axis=0).astype(np.float32)


def board_backgrounds(crops: list) -> list:
    """Фон каждой клетки. Обычно это рамка клетки; если на рамку легла пометка (кружок), берём самый частый цвет клетки."""
    rings = [ring_bg(c) for c in crops]
    ref = []
    for parity in (0, 1):
        ref.append(np.median([rings[i] for i in range(64) if (i // 8 + i % 8) % 2 == parity], axis=0))
    out = []
    for i, c in enumerate(crops):
        r, r_ref = rings[i], ref[(i // 8 + i % 8) % 2]
        if float(np.abs(r - r_ref).max()) > 24:              # рамка не похожа на типичную клетку этого цвета
            m = mode_bg(c)
            if float(np.abs(m - r_ref).max()) <= 24:         # а самый частый цвет — похож: значит, рамку испортили
                out.append(m)
                continue
        out.append(r)
    return out


def mode_bg(img: np.ndarray) -> np.ndarray:
    """Самый частый цвет в клетке."""
    q = (img >> 4).astype(np.int32)
    code = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    mode = int(np.argmax(np.bincount(code.ravel(), minlength=4096)))
    centre = np.array([(mode >> 8) & 15, (mode >> 4) & 15, mode & 15], np.int16) * 16 + 8
    near = np.abs(img.astype(np.int16) - centre).max(axis=2) <= 20
    if int(near.sum()) < 50:
        return centre.astype(np.float32)
    return np.median(img[near], axis=0).astype(np.float32)


def strip_overlays(crops: list, bgs: list):
    """Убирает с клеток цветные стрелки и кружки, нарисованные поверх доски. → (чистые клетки, доля закрашенного).

    Края фигур — это смесь цвета фона с серым (чёрным или белым), у них та же «цветность», что у фона.
    Стрелка же имеет свой цвет, который с фоном не сводится — такие пиксели заменяем фоном клетки.
    """
    arr = np.stack(crops).astype(np.float32)                              # (клеток, h, w, 3)
    chroma = arr - arr.mean(axis=3, keepdims=True)
    bg = np.stack(bgs).astype(np.float32)
    bc = bg - bg.mean(axis=1, keepdims=True)
    n2 = (bc * bc).sum(axis=1)
    lam = np.clip(np.einsum("nhwc,nc->nhw", chroma, bc) / np.maximum(n2, 1e-6)[:, None, None], 0.0, 1.0)
    lam[n2 <= 4.0] = 0.0
    dist = np.linalg.norm(chroma - lam[..., None] * bc[:, None, None, :], axis=3)
    mask = dist > 40.0
    frac = mask.mean(axis=(1, 2))
    out = list(crops)
    for i in np.nonzero(frac >= 0.01)[0]:
        clean = crops[i].copy()
        clean[cv2.dilate(mask[i].astype(np.uint8), K3) > 0] = bgs[i].astype(np.uint8)
        out[i] = clean
    return out, [float(f) for f in frac]


def detect_last_move(bgs: np.ndarray, infos: list):
    """Сайты подсвечивают две клетки последнего хода. → (откуда, куда) в индексах экрана или None."""
    dev = np.zeros(64)
    for parity in (0, 1):
        idx = [i for i in range(64) if (i // 8 + i % 8) % 2 == parity]
        med = np.median(bgs[idx], axis=0)
        dev[idx] = np.abs(bgs[idx] - med).max(axis=1)
    flagged = [i for i in range(64) if dev[i] >= 24]
    if len(flagged) != 2:
        return None
    a, b = flagged
    empty_a, empty_b = infos[a] is None, infos[b] is None
    if empty_a == empty_b:                      # откуда — пустая клетка, куда — с фигурой
        return None
    return (a, b) if empty_a else (b, a)


# ═══════════════════════════════════════════════════════════════════════════
#  3. ПОЗИЦИЯ: ориентация, чей ход, рокировки, отслеживание ходов
# ═══════════════════════════════════════════════════════════════════════════

PROBLEMS_RU = {
    "NO_WHITE_KING": "нет белого короля", "NO_BLACK_KING": "нет чёрного короля",
    "TOO_MANY_KINGS": "слишком много королей", "TOO_MANY_WHITE_PAWNS": "слишком много белых пешек",
    "TOO_MANY_BLACK_PAWNS": "слишком много чёрных пешек", "PAWNS_ON_BACKRANK": "пешка на крайней горизонтали",
    "TOO_MANY_WHITE_PIECES": "слишком много белых фигур", "TOO_MANY_BLACK_PIECES": "слишком много чёрных фигур",
    "OPPOSITE_CHECK": "шах стороне, которая не ходит", "IMPOSSIBLE_CHECK": "невозможный шах",
    "TOO_MANY_CHECKERS": "слишком много шахующих фигур", "EMPTY": "доска пуста",
}


def grid_to_map(grid: list, white_bottom: bool) -> dict:
    pm = {}
    for idx, s in enumerate(grid):
        if s:
            r, c = divmod(idx, 8)
            sq = chess.square(c, 7 - r) if white_bottom else chess.square(7 - c, r)
            pm[sq] = chess.Piece.from_symbol(s)
    return pm


def square_to_screen(sq: int, white_bottom: bool):
    f, rk = chess.square_file(sq), chess.square_rank(sq)
    return (7 - rk, f) if white_bottom else (rk, 7 - f)


GAME_FILE = APP_DIR / "game.json"


def idx_to_square(idx: int, white_bottom: bool) -> int:
    r, c = divmod(idx, 8)
    return chess.square(c, 7 - r) if white_bottom else chess.square(7 - c, r)


NO_WILD: frozenset = frozenset()


def _diff(a: dict, b: dict, wild: frozenset = NO_WILD) -> list:
    """Клетки, где расстановки различаются (клетки из wild — «нечитаемые» — не считаем)."""
    return [s for s in (a.keys() | b.keys()) if a.get(s) != b.get(s) and s not in wild]


def _dfs(board: chess.Board, tgt: dict, changed: set, depth: int, touched: frozenset, tol: int, wild: frozenset):
    for m in board.legal_moves:
        f, t = m.from_square, m.to_square
        if f not in changed and t not in changed and f not in touched and t not in touched:
            continue                           # ход не связан с отличиями — в такую цепочку не верим
        nb = board.copy(stack=False)
        nb.push(m)
        if len(_diff(nb.piece_map(), tgt, wild)) <= tol:
            return [m]
        if depth > 1:
            sub = _dfs(nb, tgt, changed, depth - 1, touched | {f, t}, tol, wild)
            if sub is not None:
                return [m] + sub
    return None


def forward_path(start: chess.Board, tgt: dict, max_depth: int, tol: int = 0, wild: frozenset = NO_WILD):
    """Цепочка из 1..max_depth полуходов от start до расстановки tgt (с допуском tol неверно прочитанных клеток)."""
    changed = set(_diff(start.piece_map(), tgt, wild))
    if len(changed) > 4 * max_depth + tol:
        return None
    for d in range(1, max_depth + 1):
        r = _dfs(start, tgt, changed, d, frozenset(), tol, wild)
        if r is not None:
            return r
    return None


def moves_html(base: chess.Board, line: list, ptr: int) -> str:
    """Ходы партии в SAN с номерами; текущий ход выделен."""
    b = base.copy(stack=False)
    parts = []
    for i, m in enumerate(line):
        san = html.escape(b.san(m))
        if i + 1 == ptr:
            san = f"<b style='color:{C['brass']}'>{san}</b>"
        elif i + 1 > ptr:                                   # ходы «из будущего» (листаем партию назад)
            san = f"<span style='color:{C['muted']}'>{san}</span>"
        if b.turn == chess.WHITE:
            parts.append(f"<span style='color:{C['muted']}'>{b.fullmove_number}.</span>&nbsp;{san}")
        elif i == 0:
            parts.append(f"<span style='color:{C['muted']}'>{b.fullmove_number}…</span>&nbsp;{san}")
        else:
            parts.append(san)
        b.push(m)
    return " ".join(parts)


class Tracker:
    """Помнит всю партию: ходы, позицию после каждого хода, рокировки, взятие на проходе, счётчики.

    Каждый новый кадр сопоставляется с историей: тот же ход, 1–3 пропущенных полухода, шаг назад/вперёд по партии,
    другой ход после отката. Единичная ошибка чтения фигуры исправляется по истории. Если сопоставить не удалось —
    начинается новая запись.
    """
    MAX_FORWARD = 3

    def __init__(self, persist: bool = True):
        self.persist = persist
        self.base: chess.Board | None = None       # позиция, с которой начата запись
        self.line: list[chess.Move] = []           # ходы партии
        self.states: list[chess.Board] = []        # states[i] — позиция после i полуходов
        self.fens: list[str] = []                  # расстановки states
        self.ptr = 0                               # на каком полуходе сейчас экран
        self.white_bottom = True
        self.hint_move: chess.Move | None = None   # последний ход по подсветке сайта (если запись началась с середины)
        self.turn_certain = False                  # очередь хода известна точно (не угадана)
        self.premove = ""                           # предход на экране (SAN), если он сейчас виден
        self.fail_diff = 0                         # на сколько клеток картинка отличается от записанной партии (при отказе)

    @property
    def board(self) -> chess.Board | None:
        return self.states[self.ptr] if self.states else None

    @property
    def from_start(self) -> bool:
        """Запись начата с начальной позиции: рокировки и очередь хода известны точно."""
        b = self.base
        return b is not None and b.fen() == chess.STARTING_FEN

    def reset(self):
        self.base, self.line, self.states, self.fens, self.ptr, self.hint_move = None, [], [], [], 0, None
        self.save()

    # ── сохранение между запусками ────────────────────────────────────────
    def save(self):
        if not self.persist:
            return
        try:
            if self.base is None:
                GAME_FILE.unlink(missing_ok=True)
                return
            APP_DIR.mkdir(parents=True, exist_ok=True)
            GAME_FILE.write_text(json.dumps({"base": self.base.fen(), "moves": [m.uci() for m in self.line],
                                             "ptr": self.ptr}), encoding="utf-8")
        except Exception:
            pass

    def load(self):
        try:
            data = json.loads(GAME_FILE.read_text(encoding="utf-8"))
            base = chess.Board(data["base"])
            states, line, cur = [base.copy(stack=False)], [], base
            for uci in data["moves"]:
                m = chess.Move.from_uci(uci)
                if m not in cur.legal_moves:
                    return
                cur = cur.copy(stack=False)
                cur.push(m)
                states.append(cur)
                line.append(m)
            self.base, self.line, self.states = base, line, states
            self.fens = [b.board_fen() for b in states]
            self.ptr = max(0, min(int(data.get("ptr", len(line))), len(line)))
            self.turn_certain = True
        except Exception:
            pass

    def pgn(self) -> str:
        import chess.pgn
        if self.base is None:
            return ""
        game = chess.pgn.Game()
        game.headers["Event"] = "FEN Scanner"
        game.headers["Result"] = "*"
        if self.base.fen() != chess.STARTING_FEN:
            game.setup(self.base)
        node = game
        for m in self.line:
            node = node.add_variation(m)
        return str(game)

    # ── внутреннее ────────────────────────────────────────────────────────
    @staticmethod
    def _orient_hint(grid: list) -> float:
        w = [i // 8 for i, s in enumerate(grid) if s and s.isupper()]
        b = [i // 8 for i, s in enumerate(grid) if s and s.islower()]
        return (float(np.mean(w)) - float(np.mean(b))) if w and b else 0.0

    @staticmethod
    def _castling(pm: dict) -> int:
        P = chess.Piece
        rights = 0
        if pm.get(chess.E1) == P(chess.KING, chess.WHITE):
            if pm.get(chess.H1) == P(chess.ROOK, chess.WHITE):
                rights |= chess.BB_H1
            if pm.get(chess.A1) == P(chess.ROOK, chess.WHITE):
                rights |= chess.BB_A1
        if pm.get(chess.E8) == P(chess.KING, chess.BLACK):
            if pm.get(chess.H8) == P(chess.ROOK, chess.BLACK):
                rights |= chess.BB_H8
            if pm.get(chess.A8) == P(chess.ROOK, chess.BLACK):
                rights |= chess.BB_A8
        return rights

    def _push_path(self, path: list):
        """Дописывает ходы к текущему положению; всё, что было «после», считается другим вариантом и отбрасывается."""
        del self.line[self.ptr:]
        del self.states[self.ptr + 1:]
        del self.fens[self.ptr + 1:]
        for m in path:
            nb = self.states[-1].copy(stack=False)
            nb.push(m)
            self.states.append(nb)
            self.fens.append(nb.board_fen())
            self.line.append(m)
            self.ptr += 1

    def _follow(self, tgt: dict, ov: frozenset = NO_WILD, low: frozenset = NO_WILD):
        """Сопоставление экрана с историей.

        ov — клетки под стрелками/кружками: они не могут «создавать» ходы (стрелка d2→d4 не ход пешки), поэтому
        сначала сравниваем без них. low — клетки с неуверенно прочитанной фигурой, их игнорируем только в последнюю очередь.
        """
        if ov:
            r = self._follow_core(tgt, ov)
            if r is not None:
                return r
        r = self._follow_core(tgt, NO_WILD)
        if r is None and (ov or low):
            r = self._follow_core(tgt, ov | low)
        return r

    def _same(self, j: int, tgt: dict, wild: frozenset) -> bool:
        if not wild:
            return self.fens[j] == self._tfen
        return not _diff(self.states[j].piece_map(), tgt, wild)

    def _corrections(self, board: chess.Board, tgt: dict) -> list:
        bpm = board.piece_map()
        return [(s, bpm.get(s)) for s in _diff(bpm, tgt)]

    def _follow_core(self, tgt: dict, wild: frozenset):
        """Сопоставляет экран с историей. → список исправленных клеток [(клетка, фигура по истории)] или None."""
        tmp = chess.Board(None)
        tmp.set_piece_map(tgt)
        self._tfen = tmp.board_fen()
        cur = self.board
        if self._same(self.ptr, tgt, wild):
            return self._corrections(cur, tgt)
        if self._tfen == chess.STARTING_BOARD_FEN and self.ptr >= 3:      # доска вернулась к началу — это новая партия
            return None
        # уже записанное «будущее» (листаем партию вперёд)
        for j in range(self.ptr + 1, len(self.fens)):
            if self._same(j, tgt, wild):
                self.ptr = j
                return self._corrections(self.board, tgt)
        # новые ходы
        path = forward_path(cur, tgt, self.MAX_FORWARD, 0, wild)
        if path:
            self._push_path(path)
            return self._corrections(self.board, tgt)
        # возврат к ранее виденной позиции (взятие хода назад, листание партии)
        for j in range(self.ptr - 1, -1, -1):
            if self._same(j, tgt, wild):
                self.ptr = j
                return self._corrections(self.board, tgt)
        # откат и другой ход
        for j in range(self.ptr - 1, max(-1, self.ptr - 13), -1):
            path = forward_path(self.states[j], tgt, 2, 0, wild)
            if path:
                self.ptr = j
                self._push_path(path)
                return self._corrections(self.board, tgt)
        # запись только началась и очередь хода угадана неверно
        if not self.line and not self.turn_certain:
            flipped = cur.copy(stack=False)
            flipped.turn = not flipped.turn
            flipped.ep_square = None
            path = forward_path(flipped, tgt, self.MAX_FORWARD, 0, wild)
            if path:
                self.base, self.states[0], self.ptr = flipped.copy(stack=False), flipped, 0
                self.turn_certain = True
                self._push_path(path)
                return self._corrections(self.board, tgt)
        # предход: своя фигура «уже» стоит на новом месте, хотя ход соперника
        if self.line or self.turn_certain:
            other = cur.copy(stack=False)
            other.turn = not other.turn
            other.ep_square = None
            path = forward_path(other, tgt, 1, 0, wild)
            if path:
                self.premove = other.san(path[0])
                return []
        # ошибка чтения в одной клетке: верим истории ходов
        bad = _diff(cur.piece_map(), tgt, wild)
        if len(bad) <= 1:
            return self._corrections(cur, tgt)
        path = forward_path(cur, tgt, 2, 1, wild)
        if path:
            self._push_path(path)
            return self._corrections(self.board, tgt)
        return None

    def _restart(self, pm: dict, wb: bool, hl):
        tmp = chess.Board(None)
        tmp.set_piece_map(pm)
        self.hint_move = None
        self.turn_certain = False
        if tmp.board_fen() == chess.STARTING_BOARD_FEN:
            b = chess.Board()
            self.turn_certain = True
        else:
            b = tmp
            b.castling_rights = self._castling(pm)
            decided = False
            if hl is not None:                                   # чей ход — по подсветке последнего хода на сайте
                f, t = idx_to_square(hl[0], wb), idx_to_square(hl[1], wb)
                mover = pm.get(t)
                if mover is not None and pm.get(f) is None:
                    b.turn = not mover.color
                    if not (b.status() & chess.STATUS_OPPOSITE_CHECK):
                        decided = True
                        self.turn_certain = True
                        self.hint_move = chess.Move(f, t)
                        if (mover.piece_type == chess.PAWN and chess.square_file(f) == chess.square_file(t)
                                and abs(chess.square_rank(f) - chess.square_rank(t)) == 2):
                            b.ep_square = chess.square(chess.square_file(f), (chess.square_rank(f) + chess.square_rank(t)) // 2)
                            if b.status() & chess.STATUS_INVALID_EP_SQUARE:
                                b.ep_square = None
            if not decided:
                ok = []
                for t in (chess.WHITE, chess.BLACK):
                    b.turn = t
                    if not (b.status() & chess.STATUS_OPPOSITE_CHECK):
                        ok.append(t)
                b.turn = ok[0] if len(ok) == 1 else chess.WHITE
        self.base = b.copy(stack=False)
        self.states = [b.copy(stack=False)]
        self.fens = [b.board_fen()]
        self.line, self.ptr = [], 0

    def update(self, grid: list, orient_mode: str, turn_mode: str, hl=None, wild=None, allow_restart: bool = True):
        """→ (доска для вывода, white_bottom, последний ход | None, исправления по истории, предход SAN)
        или None, если картинка не согласуется с историей, а перезапускать запись пока рано."""
        hint = self._orient_hint(grid)
        if orient_mode == "white":
            order = [True]
        elif orient_mode == "black":
            order = [False]
        else:
            first = self.white_bottom if abs(hint) < 0.4 else hint > 0
            order = [first, not first]

        self.premove = ""
        chosen, corrections = None, []
        if self.board is not None:
            for wb in order:
                ov_idx, low_idx = wild if wild else ((), ())
                r = self._follow(grid_to_map(grid, wb), frozenset(idx_to_square(i, wb) for i in ov_idx),
                                 frozenset(idx_to_square(i, wb) for i in low_idx))
                if r is not None:
                    chosen, corrections = wb, r
                    break
        if chosen is None:
            first_pm = chess.Board(None)
            first_pm.set_piece_map(grid_to_map(grid, order[0]))
            if self.board is not None and not allow_restart and first_pm.board_fen() != chess.STARTING_BOARD_FEN:
                self.fail_diff = min(len(_diff(self.board.piece_map(), grid_to_map(grid, wb))) for wb in order)
                return None
            chosen = order[0]
            self._restart(grid_to_map(grid, chosen), chosen, hl)
        self.white_bottom = chosen
        self.save()

        out = self.board.copy(stack=False)
        if turn_mode in ("w", "b"):
            out.turn = chess.WHITE if turn_mode == "w" else chess.BLACK
            out.ep_square = None
        move = self.line[self.ptr - 1] if self.ptr > 0 else self.hint_move
        return out, chosen, move, corrections, self.premove




# ═══════════════════════════════════════════════════════════════════════════
#  4. ДВИЖОК: кадр → результат
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class FrameResult:
    found: bool = False
    pending: bool = False
    msg: str = ""
    fen: str = ""
    grid: list = field(default_factory=lambda: [""] * 64)    # расстановка «как на экране», слева-направо, сверху-вниз
    conf: list = field(default_factory=lambda: [1.0] * 64)
    white_bottom: bool = True
    turn: str = "w"
    castling: str = "-"
    last_move: tuple | None = None
    problems: list = field(default_factory=list)
    geom: tuple | None = None
    os_rect: tuple | None = None   # где доска на экране в координатах ОС: (x, y, ширина, высота)
    n_pieces: int = 0
    ms: float = 0.0
    notice: str = ""
    searched: bool = False
    license_ok: bool = True        # False — лицензия перестала действовать (сканер остановлен)
    held: bool = False             # кадр нечитаем (стрелки, предход…) — показываем последнюю верную позицию
    premove: str = ""             # предход, замеченный на экране (текст)
    moves_html: str = ""          # записанные ходы партии
    n_plies: int = 0
    from_start: bool = False       # запись начата с начальной позиции
    corrected: list = field(default_factory=list)   # клетки, исправленные по истории ходов


class Engine:
    def __init__(self, persist: bool = True):
        self.lib = Library()
        self.lib.load_builtin()
        self.lib.load_saved()
        self.lock = threading.RLock()
        self.tracker = Tracker(persist)
        if persist:
            self.tracker.load()
        self._hl = None
        self.ignore_overlays = True          # игнорировать стрелки и кружки, нарисованные на доске
        self._held_key = None
        self._held_since = 0.0
        self._last_valid = 0.0
        self.turn_mode, self.orient_mode, self.auto_learn = "auto", "auto", True
        self.geom: BoardGeom | None = None
        self.ref_score = 0.0
        self.last_infos: list = [None] * 64
        self._cand = None
        self._cand_n = 0
        self._accepted = None
        self._accept_now = False
        self._learned_for_start = False
        self.last_result = FrameResult()
        self.pending_notice = ""
        self._last_frame = None
        self._last_geom: BoardGeom | None = None

    def save_debug(self) -> str:
        """Сохраняет снимок доски и распознанную позицию — удобно приложить к сообщению об ошибке распознавания."""
        with self.lock:
            if self._last_frame is None or self._last_geom is None:
                return "Пока нечего сохранять: доска не найдена"
            g, fr = self._last_geom, self._last_frame
            x1, y1 = max(0, int(g.x) - 12), max(0, int(g.y) - 12)
            x2, y2 = min(fr.shape[1], int(g.x + 8 * g.cw) + 12), min(fr.shape[0], int(g.y + 8 * g.ch) + 12)
            folder = APP_DIR / "debug"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(folder / f"board_{stamp}.png"), fr[y1:y2, x1:x2])
            (folder / f"board_{stamp}.txt").write_text(self.last_result.fen + "\n", encoding="utf-8")
            return f"Снимок сохранён: {folder}"

    def locked_monitor(self):
        return self.geom.mon if self.geom else None

    def drop_lock(self):
        with self.lock:
            self.geom = None
            self._cand = self._accepted = None
            self.last_result = FrameResult()

    def reset_position(self):
        """Новая партия: забыть историю ходов."""
        with self.lock:
            self.tracker.reset()
            self._accepted = None
            self._accept_now = True

    def refresh(self):
        """Пересчитать позицию заново (история ходов остаётся)."""
        with self.lock:
            self._accepted = None
            self._accept_now = True

    # ── обучение ──────────────────────────────────────────────────────────
    def _learn(self, expected: dict, src: str = "learned"):
        ref = hh_reference(self.last_infos)
        for idx, sym in expected.items():
            info = self.last_infos[idx]
            self.lib.add(sym, info.mask, info.lum, sym.isupper(), src, ref)
        self.lib.save()
        self._accept_now = True

    def learn_start_now(self) -> str:
        with self.lock:
            exp = start_expectation(self.last_infos)
            if exp is None:
                return "Сейчас на доске не начальная позиция — расставьте фигуры и повторите"
            self._learn(exp)
            return "Запомнил фигуры с вашей доски"

    def teach(self, r: int, c: int, sym: str) -> str:
        with self.lock:
            info = self.last_infos[r * 8 + c]
            if info is None:
                return "На этой клетке фигура не найдена"
            self.lib.add(sym, info.mask, info.lum, sym.isupper(), "user", hh_reference(self.last_infos))
            self.lib.save()
            self._accept_now = True
            return "Запомнил, исправлю на следующем кадре"

    def forget(self):
        with self.lock:
            self.lib.forget_learned()
            self._accept_now = True

    # ── основной разбор кадра ─────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray, mon: int = 0, allow_search: bool = True,
                      immediate: bool = False) -> FrameResult:
        t0 = time.perf_counter()
        if not lic.guard.ok():
            return FrameResult(msg=lic.guard.info.message, license_ok=False)
        with self.lock:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = None
            if self.geom is not None and self.geom.mon == mon:
                g = refine_board(gray, self.geom)
                if g is None or g.score < max(MIN_SCORE, 0.45 * self.ref_score):
                    g, self.geom = None, None
                else:
                    g.mon, self.geom = mon, g
            if g is None:
                if not allow_search:
                    return FrameResult()
                g = find_board(gray)
                if g is None:
                    return FrameResult(searched=True)
                g.mon, self.geom, self.ref_score = mon, g, g.score
            res = self._read(frame, g, immediate)
            res.ms = (time.perf_counter() - t0) * 1000.0
            return res

    HOLD_S = 6.0           # сколько держим последнюю верную позицию, пока картинка нечитаема
    RESTART_FAR_S = 0.8    # картинка сильно отличается от партии (другая партия, задача) — быстро начинаем заново
    RESTART_NEAR_S = 4.0   # отличается мало (перетаскивание фигуры, пометки) — ждём, не теряя историю

    def _held_result(self, geom, msg: str = "", n: int = 0) -> FrameResult:
        """Кадр нечитаем (стрелки, предход, перетаскивание): показываем последнюю верную позицию."""
        if self.last_result.found and self.last_result.fen and time.time() - self._last_valid <= self.HOLD_S:
            return replace(self.last_result, geom=geom, held=True, notice="")
        return FrameResult(found=True, msg=msg, geom=geom, n_pieces=n, pending=not msg)

    def _read(self, frame: np.ndarray, g: BoardGeom, immediate: bool) -> FrameResult:
        now = time.time()
        geom = (g.mon, int(g.x), int(g.y), int(8 * g.cw), int(8 * g.ch))
        raw = [square_crop(frame, g, r, c) for r in range(8) for c in range(8)]
        bgs = board_backgrounds(raw)
        crops, overlay = raw, [False] * 64
        if self.ignore_overlays:
            cleaned, fracs = strip_overlays(raw, bgs)
            flags = [f >= 0.05 for f in fracs]
            if 0 < sum(flags) <= 24:                    # больше — это, скорее всего, цветные фигуры, а не стрелки
                crops, overlay = cleaned, flags
        infos = [analyze_square(cr) for cr in crops]
        if self.ignore_overlays and any(overlay) and sum(i is not None for i in infos) < 2:
            infos = [analyze_square(cr) for cr in raw]        # чистка стёрла всё — значит, фигуры цветные
            overlay = [False] * 64
        self._hl = detect_last_move(np.array(bgs), infos)
        self.last_infos = infos
        self._last_frame, self._last_geom = frame, g
        n = sum(i is not None for i in infos)
        if n > 32 or n < 2:
            msg = ("Не удаётся прочитать фигуры: у доски, похоже, текстурная тема. Выберите плоскую тему."
                   if n > 32 else "На доске нет фигур")
            return self._held_result(geom, msg, n)

        grid, conf = [""] * 64, [1.0] * 64
        ref = hh_reference(infos)
        for idx, info in enumerate(infos):
            if info is not None:
                t, white, c = self.lib.classify(info.feat, info.lum, ref)
                grid[idx] = t.upper() if white else t
                conf[idx] = c
        wild = ({i for i in range(64) if overlay[i]}, {i for i in range(64) if grid[i] and conf[i] < 0.45})

        key = tuple(grid)
        if immediate or self._accept_now:
            self._cand, self._cand_n = key, 2
        elif key == self._cand:
            self._cand_n += 1
        else:
            self._cand, self._cand_n = key, 1

        if self._cand_n < 2 and self._accepted is None:
            return FrameResult(found=True, pending=True, geom=geom, n_pieces=n)
        if self._cand_n >= 2:
            if key == self._accepted:
                self._held_key = None
                self._last_valid = now
            else:
                retry = self._held_key == key and now - self._held_since >= (
                    self.RESTART_FAR_S if self.tracker.fail_diff >= 8 else self.RESTART_NEAR_S)
                if self._held_key == key and not retry:
                    return self._held_result(geom, "", n)       # то же нечитаемое состояние — ждём
                built = self._build_result(grid, conf, geom, n, infos, wild, allow_restart=retry or self._accepted is None)
                if built is None:                                # не сходится с историей партии
                    self._held_key, self._held_since = key, now
                    return self._held_result(geom, "", n)
                self._accepted, self._accept_now, self._held_key = key, False, None
                self.last_result, self._last_valid = built, now
        res = replace(self.last_result, geom=geom, notice=self.pending_notice, held=False)   # уведомление показываем один раз
        self.pending_notice = ""
        return res

    def _build_result(self, grid, conf, geom, n, infos, wild=None, allow_restart: bool = True):
        exp = start_expectation(infos)
        if exp is None:
            self._learned_for_start = False
        elif self.auto_learn and not self._learned_for_start:
            self._learned_for_start = True
            ok = all(grid[i] == s and conf[i] >= 0.88 for i, s in exp.items())
            if not ok:
                self._learn(exp)
                self.pending_notice = "Запомнил фигуры с вашей доски по начальной позиции"

        out = self.tracker.update(grid, self.orient_mode, self.turn_mode, self._hl, wild, allow_restart)
        if out is None:
            return None
        board, white_bottom, move, corr, premove = out
        problems = []
        status = board.status()
        for flag in chess.Status:
            if flag != chess.Status.VALID and flag in status and flag.name in PROBLEMS_RU:
                problems.append(PROBLEMS_RU[flag.name])
        last = None
        if move is not None:
            last = (square_to_screen(move.from_square, white_bottom), square_to_screen(move.to_square, white_bottom))
        # на экране показываем то, что записано в FEN (с поправками по истории ходов)
        grid_out, conf_out, fixed = [""] * 64, list(conf), []
        for sq, pc in board.piece_map().items():
            r, c = square_to_screen(sq, white_bottom)
            grid_out[r * 8 + c] = pc.symbol()
        for sq, _ in corr:
            r, c = square_to_screen(sq, white_bottom)
            conf_out[r * 8 + c] = 0.0
            fixed.append(r * 8 + c)
        tr = self.tracker
        return FrameResult(
            found=True, fen=board.fen(), grid=grid_out, conf=conf_out, white_bottom=white_bottom,
            turn="w" if board.turn == chess.WHITE else "b", castling=board.castling_xfen(), last_move=last,
            problems=problems, geom=geom, n_pieces=n, moves_html=moves_html(tr.base, tr.line, tr.ptr),
            n_plies=len(tr.line), from_start=tr.from_start, corrected=fixed, premove=premove)

    def get_pgn(self) -> str:
        with self.lock:
            return self.tracker.pgn()
