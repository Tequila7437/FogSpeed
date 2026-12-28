import re
import numpy as np

LEADCAT = (
    "vehicle.car",
    "vehicle.truck",
    "vehicle.bus",
    "vehicle.trailer",
    "vehicle.construction",
    "vehicle.emergency",
)
NEG = re.compile("\\bno lead (vehicle|car)\\b|\\bno (vehicle|car) (ahead|in front)\\b", re.I)
LEAD = re.compile(
    "\\blead (vehicle|car)\\b|\\b(vehicle|car) (ahead|in front)\\b|\\bstopped (vehicle|car)\\b|\\bparked (vehicle|car)\\b",
    re.I,
)
CLEARCLAIM = re.compile(
    "lane is clear|clear ahead|road is clear|path is clear|no lead (vehicle|car)", re.I
)
EGO_F, EGO_R, EGO_HW, CAM_X = (3.43, 0.65, 0.85, 1.7)


def coc_text(r):
    return r["coc"] if isinstance(r["coc"], str) else " ".join(map(str, r["coc"]))


def lead_mention(c):
    return bool(LEAD.search(NEG.sub(" ", c)))


def centerline(gt):
    pts = np.vstack([[0.0, 0.0], gt])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if seg.sum() < 2.0:
        return np.array([[0.0, 0.0], [80.0, 0.0]])
    keep = np.concatenate([[True], seg > 1e-06])
    pts = pts[keep]
    end = pts[-1]
    j = len(pts) - 2
    while j > 0 and np.linalg.norm(end - pts[j]) < 1.0:
        j -= 1
    h = (end - pts[j]) / np.linalg.norm(end - pts[j])
    return np.vstack([pts, end + 80.0 * h])


def project(poly, p):
    a, b = (poly[:-1], poly[1:])
    d = b - a
    L = np.linalg.norm(d, axis=1)
    u = np.clip(((p - a) * d).sum(1) / np.maximum(L, 1e-09) ** 2, 0, 1)
    q = a + u[:, None] * d
    dist = np.linalg.norm(p - q, axis=1)
    i = int(np.argmin(dist))
    cum = np.concatenate([[0], np.cumsum(L)])
    return (float(dist[i]), float(cum[i] + u[i] * L[i]))
