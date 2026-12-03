"""FLARE-Alert: classification of a ZTF source at every alert, from the alert stream alone.

    from flare import alerts
    clf = alerts.load()                                  # models/alerts8 or $FLARE_ALERTS_DIR
    out = clf.predict(candidate, prv_candidates, cross_matches)

``candidate`` is the ``candidate`` record of the alert being classified, ``prv_candidates`` the
earlier detections of the same object (the records of the alert packet, or the full history a
broker keeps) and ``cross_matches`` the catalogue matches of BOOM for the object (optional).
The answer holds the probabilities of eight classes (NuclearAGN, CVLike, StellarVariable, TDE,
SNIa, SESN, HydrogenRichCC, SLSN), the decision and the 90% conformal prediction set.

The classifier is the bundle ``flare_boom8_hier``: 12 flat LightGBM models and 12 hierarchical
chains (family, then class within the family), half of them with the 30 host and catalogue
columns of ``flare-rs``. Each model reads the 160 FLARE light-curve features of the detections up
to the alert (first 100 days, at most 384 detections), 46 values of the alert itself and two
counters. One detection is one alert: the light curve is built from the alert candidates without
merging, as in the training set.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from .config import MODELS_DIR

HORIZON_DAYS = 100.0
MAX_EVENTS = 384
MISSING = -999.0
ZP = 23.9                      # magnitudes become micro-jansky fluxes, as in the training set
BANDS = {1: "g", 2: "r", 3: "i"}
COLOUR_TOL_DAYS = 1.0

ALERT_KEYS = [
    "sgscore1", "sgscore2", "distpsnr1", "distpsnr2", "nmtchps", "sharpnr", "scorr", "ra", "dec",
    "diffmaglim", "sky", "ndethist", "ncovhist", "sigmapsf", "chinr", "magpsf", "classtar", "fid",
    "rb", "chipsf", "distnr", "magnr", "ranr", "decnr", "fwhm", "srmag1", "sgmag1", "simag1",
    "szmag1", "srmag2", "sgmag2", "simag2", "szmag2", "clrcoeff", "clrcounc", "zpclrcov",
]
HISTORY_KEYS = [
    "days_since_peak", "days_to_peak", "age_sum_days", "peakmag_so_far", "maxmag_so_far",
    "max_over_peak_mag", "n_photometry_total", "n_photometry_fid_1", "n_photometry_fid_2",
    "n_photometry_fid_3",
]
META_COLUMNS = ALERT_KEYS + HISTORY_KEYS
EVENT_COLUMNS = ["dt", "dt_prev", "band_id", "logflux", "logflux_err", "band_ztfg", "band_ztfr",
                 "band_ztfi", "g_r", "g_r_err", "r_i", "r_i_err", "has_g_r", "has_r_i"]


def _f(record, key):
    try:
        v = float(record.get(key))
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


# --- light curve -------------------------------------------------------------------------------

def detections(candidates) -> np.ndarray:
    """(n, 4) array of jd, fid, magpsf, sigmapsf of the usable detections, in time order."""
    rows = []
    for c in candidates:
        jd, mag, err = _f(c, "jd"), _f(c, "magpsf"), _f(c, "sigmapsf")
        try:
            fid = int(c.get("fid", 0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(jd) and math.isfinite(mag) and math.isfinite(err) and fid in BANDS:
            rows.append((jd, fid, mag, err))
    out = np.array(rows, dtype=np.float64).reshape(-1, 4)
    return out[np.argsort(out[:, 0], kind="stable")] if len(out) else out


def _nearest(t, t_other, v_other, e_other):
    """value and error of the other band nearest in time (within COLOUR_TOL_DAYS), else NaN."""
    val = np.full(len(t), np.nan)
    err = np.full(len(t), np.nan)
    if len(t_other) == 0:
        return val, err
    j = np.searchsorted(t_other, t)
    for i, tt in enumerate(t):
        best = None
        for k in (j[i] - 1, j[i]):            # the earlier neighbour wins a tie, as pandas.merge_asof
            if 0 <= k < len(t_other):
                d = abs(t_other[k] - tt)
                if d <= COLOUR_TOL_DAYS and (best is None or d < best[0]):
                    best = (d, k)
        if best is not None:
            val[i], err[i] = v_other[best[1]], e_other[best[1]]
    return val, err


def event_array(det: np.ndarray) -> np.ndarray:
    """The (n, 14) event array of the training set (EVENT_COLUMNS) from ``detections``."""
    n = len(det)
    out = np.zeros((n, len(EVENT_COLUMNS)), dtype=np.float32)
    if n == 0:
        return out
    mjd = (det[:, 0] - 2400000.5) - (det[:, 0] - 2400000.5).min()
    fid = det[:, 1].astype(int)
    flux = 10 ** (-0.4 * (det[:, 2] - ZP))
    flux_err = (det[:, 3] / (2.5 / np.log(10))) * flux
    f = np.clip(flux.astype(np.float32), 1e-6, None)
    out[:, 0] = (mjd - mjd[0]).astype(np.float32)
    out[:, 1] = np.diff(np.r_[mjd[0], mjd]).astype(np.float32)
    out[:, 2] = fid - 1
    out[:, 3] = np.log10(f)
    out[:, 4] = flux_err.astype(np.float32) / np.log(10) / f
    for b in range(3):
        out[:, 5 + b] = fid == b + 1
    mag = -2.5 * np.log10(f).astype(np.float64)
    sig = 2.5 / np.log(10) * flux_err / f
    g, r, i = (fid == 1), (fid == 2), (fid == 3)
    out[:, 8:12] = np.nan
    v, e = _nearest(mjd[g], mjd[r], mag[r], sig[r])
    out[g, 8], out[g, 9] = mag[g] - v, np.sqrt(sig[g] ** 2 + e ** 2)
    v, e = _nearest(mjd[r], mjd[i], mag[i], sig[i])
    out[r, 10], out[r, 11] = mag[r] - v, np.sqrt(sig[r] ** 2 + e ** 2)
    out[:, 12] = np.isfinite(out[:, 8])
    out[:, 13] = np.isfinite(out[:, 10])
    return out


def history_values(det: np.ndarray, jd: float) -> list:
    """The ten light-curve summaries of the detections up to ``jd`` (HISTORY_KEYS)."""
    d = det[det[:, 0] <= jd]
    if len(d) == 0:
        return [MISSING] * 6 + [0.0, 0.0, 0.0, 0.0]
    flux = 10 ** (-0.4 * (d[:, 2] - ZP))
    peak = int(np.argmax(flux))
    since = float(d[:, 0].max() - d[peak, 0])
    to = float(d[peak, 0] - d[:, 0].min())
    mag = -2.5 * np.log10(np.clip(flux, 1e-12, None))
    pk, mx = float(np.nanmin(mag)), float(np.nanmax(mag))
    ratio = mx / pk if pk != 0 else MISSING
    counts = [float(len(d))] + [float(np.sum(d[:, 1] == k)) for k in (1, 2, 3)]
    return [since, to, since + to, pk, mx, ratio] + counts


def meta_vector(candidate: dict, det: np.ndarray) -> np.ndarray:
    """The 46 alert values of the training set (META_COLUMNS) for one alert candidate."""
    vals = []
    for k in ALERT_KEYS:
        v = candidate.get(k, MISSING)
        try:
            v = float(v)
            if k == "ra":
                v = v / 180.0 - 1.0
            elif k == "dec":
                v = v / 90.0
        except (TypeError, ValueError):
            v = MISSING
        vals.append(v)
    m = np.array(vals + history_values(det, float(candidate["jd"])), dtype=np.float32)
    m[~np.isfinite(m)] = np.nan
    return m


def prefix_window(k: int, horizon_end: int) -> tuple:
    """First and one-past-last detection read by the light-curve features at alert ``k``."""
    end = min(int(k) + 1, int(horizon_end))
    if end <= 0:
        return max(0, int(k)), max(0, int(k)) + 1
    return max(0, end - MAX_EVENTS), end


def grid(n: int, count: int = 16, min_events: int = 2) -> list:
    """The alerts at which an object is scored for the object-level average (early ones denser)."""
    lo, hi = max(0, min_events - 1), n - 1
    if n <= 0 or hi < lo:
        return []
    every = list(range(lo, hi + 1))
    if len(every) <= count:
        return every
    raw = lo + np.round((np.linspace(0.0, 1.0, count) ** 1.7) * (hi - lo)).astype(int)
    vals = sorted({int(v) for v in raw.tolist()} | {hi})
    return vals[:count - 1] + [hi] if len(vals) > count else vals


# --- catalogue context ---------------------------------------------------------------------------

CONTEXT_COLUMNS = [
    "host_sep", "host_r", "host_i", "host_gr", "host_ri", "host_iz", "host_ext", "n_ext_30",
    "near_sep", "near_ext", "M_pseudo", "gaia_sep", "parallax", "parallax_over_error", "pm",
    "pm_over_error", "gaia_g", "ruwe", "wise_sep", "w1", "w1w2", "w2w3", "pos_sep", "pos_g",
    "pos_r", "pos_i", "pos_gr", "pos_ri", "pos_star", "pos_ndet",
]


def _lumdist_mpc(z: float) -> float:
    if not (math.isfinite(z) and 0 < z < 5):
        return math.nan
    x = np.linspace(0, z, 2048)
    einv = 1.0 / np.sqrt(0.3 * (1 + x) ** 3 + 0.7)
    return float(np.sum((einv[1:] + einv[:-1]) / 2 * np.diff(x)) * 299792.458 / 70.0 * (1 + z))


def context_vector(cross_matches: dict | None, peak: float = math.nan) -> np.ndarray:
    """The 30 host and catalogue columns from the cross matches BOOM stores for an object
    (Gaia_DR3, LSDR10, AllWISE, PS1_DR2), with the definitions of ``flare-rs``. ``peak`` is
    ``peakmag_so_far`` of the alert. Missing catalogues leave NaN."""
    o = dict.fromkeys(CONTEXT_COLUMNS, math.nan)
    xm = cross_matches or {}

    def nearest(rows):
        rows = [r for r in rows or [] if math.isfinite(_f(r, "distance_arcsec"))] or list(rows or [])
        return min(rows, key=lambda r: _f(r, "distance_arcsec") if math.isfinite(_f(r, "distance_arcsec")) else 1e9) if rows else None

    def mag(x):
        return 22.5 - 2.5 * math.log10(x) if math.isfinite(x) and x > 0 else math.nan

    def extended(r):
        return str(r.get("objtype", r.get("type", "x"))).strip() != "PSF"

    g = nearest(xm.get("Gaia_DR3"))
    if g:
        plx, pe = _f(g, "parallax"), _f(g, "parallax_error")
        pm = math.hypot(_f(g, "pmra"), _f(g, "pmdec"))
        pme = math.hypot(_f(g, "pmra_error"), _f(g, "pmdec_error"))
        o.update(gaia_sep=_f(g, "distance_arcsec"), parallax=plx,
                 parallax_over_error=plx / pe if pe > 0 else math.nan, pm=pm,
                 pm_over_error=pm / pme if pme > 0 else math.nan,
                 gaia_g=_f(g, "phot_g_mean_mag"), ruwe=_f(g, "ruwe"))
    w = nearest(xm.get("AllWISE"))
    if w:
        w1, w2, w3 = _f(w, "w1mpro"), _f(w, "w2mpro"), _f(w, "w3mpro")
        o.update(wise_sep=_f(w, "distance_arcsec"), w1=w1, w1w2=w1 - w2, w2w3=w2 - w3)
    ls = xm.get("LSDR10") or xm.get("lsdr10") or xm.get("LS_DR10_PHOTOZ") or []
    z_host = math.nan
    if ls:
        n = nearest(ls)
        o.update(near_sep=_f(n, "distance_arcsec"), near_ext=float(extended(n)))
        hosts = sorted([r for r in ls if extended(r)], key=lambda r: _f(r, "distance_arcsec"))
        o["n_ext_30"] = float(len(hosts))
        if hosts:
            h = hosts[0]
            mg, mr, mi, mz = (mag(_f(h, "flux_" + b)) for b in "griz")
            z = _f(h, "z_phot_median")
            z_host = z if math.isfinite(z) and z > 0 else math.nan
            o.update(host_sep=_f(h, "distance_arcsec"), host_r=mr, host_i=mi, host_gr=mg - mr,
                     host_ri=mr - mi, host_iz=mi - mz)
            if not math.isfinite(o["w1"]):       # AllWISE first, the forced WISE of the host otherwise
                l1, l2, l3 = mag(_f(h, "flux_w1")) - 2.699, mag(_f(h, "flux_w2")) - 3.339, mag(_f(h, "flux_w3")) - 5.174
                if math.isfinite(l1):
                    o.update(wise_sep=o["host_sep"], w1=l1, w1w2=l1 - l2, w2w3=l2 - l3)
                else:
                    o.update(wise_sep=math.nan, w1=math.nan, w1w2=math.nan, w2w3=math.nan)
    p = nearest(xm.get("PS1_DR2"))
    if p:
        def clean(m):
            return m if math.isfinite(m) and m > -900 else math.nan
        pg, pr, pi = (clean(_f(p, b + "MeanPSFMag")) for b in "gri")
        o.update(pos_sep=_f(p, "distance_arcsec"), pos_g=pg, pos_r=pr, pos_i=pi, pos_gr=pg - pr, pos_ri=pr - pi)
    d = _lumdist_mpc(z_host)
    if math.isfinite(d) and math.isfinite(peak):
        o["M_pseudo"] = peak - 5 * math.log10(max(d, 1e-9) * 1e5)
    # host_ext, pos_star and pos_ndet were empty in training and stay empty
    return np.array([o[c] for c in CONTEXT_COLUMNS], dtype=np.float32)


# --- design rows ---------------------------------------------------------------------------------

def base_row(events: np.ndarray, meta: np.ndarray, k: int, feature_names: list) -> np.ndarray:
    """Light-curve features of the detections up to alert ``k``, the alert values and two counters."""
    from .features import extract_from_array
    horizon_end = int(np.searchsorted(events[:, 0], HORIZON_DAYS, side="right"))
    s, e = prefix_window(k, horizon_end)
    lc = np.full(len(feature_names), np.nan, dtype=np.float32)
    try:
        arr = np.concatenate([events[s:e].astype(np.float32), np.zeros((e - s, 1), np.float32)], 1)
        f = extract_from_array(arr)
        lc = np.array([f.get(c, np.nan) for c in feature_names], dtype=np.float32)
    except Exception:  # noqa: BLE001 - a light curve too short for the features leaves them empty, as in training
        pass
    return np.concatenate([lc, meta.astype(np.float32), np.array([e - s, k], dtype=np.float32)])


def _softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class AlertClassifier:
    """The bundle ``flare_boom8_hier`` read from a directory of LightGBM text models."""

    def __init__(self, directory: str | Path):
        import lightgbm as lgb
        d = Path(directory)
        self.directory = d
        self.card = json.loads((d / "model_card.json").read_text())
        names = json.loads((d / "feature_names.json").read_text())
        self.base_names, self.context_names = names["base"], names["context"]
        assert self.context_names == CONTEXT_COLUMNS, "context columns of the bundle differ from flare.alerts"
        self.lc_names = [n[len("flare_"):] for n in self.base_names if n.startswith("flare_")]
        assert [n[len("meta_"):] for n in self.base_names if n.startswith("meta_")] == META_COLUMNS
        self.classes = self.card["classes"]
        self.families = self.card["families"]
        off = json.loads((d / "offsets.json").read_text())
        self.offsets = np.array(off["offsets"], dtype=float)
        conf = json.loads((d / "conformal.json").read_text())
        self.qhat = {a: np.array([q["qhat"][c] for c in self.classes]) for a, q in conf.items()}
        ix = self.classes.index
        self._stellar = [ix("CVLike"), ix("StellarVariable")]
        self._sn = [ix(c) for c in self.card["heads"]["Supernova"]]
        self._agn, self._tde = ix("NuclearAGN"), ix("TDE")
        load = lambda name: lgb.Booster(model_file=str(d / f"{name}.txt"))  # noqa: E731
        self.members = []
        for kind in ("noctx", "ctx"):
            for beta in ("0.5", "1.0"):
                for seed in range(3):
                    tag = f"{kind}_b{beta}"
                    self.members.append(dict(
                        kind=kind, flat=load(f"flat_{tag}_s{seed}"),
                        family=load(f"hier_{tag}_family_s{seed}"),
                        stellar=load(f"hier_{tag}_StellarVariable_s{seed}"),
                        sn=load(f"hier_{tag}_Supernova_s{seed}")))

    def predict_proba(self, base: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        """Class probabilities for design rows (``base`` (n, 208), ``context`` (n, 30) or None)."""
        base = np.atleast_2d(np.asarray(base, dtype=np.float64))
        if context is None:
            context = np.full((len(base), len(self.context_names)), np.nan)
        full = np.concatenate([base, np.atleast_2d(np.asarray(context, dtype=np.float64))], 1)
        flat = np.zeros((len(base), len(self.classes)))
        hier = np.zeros_like(flat)
        for m in self.members:
            X = full if m["kind"] == "ctx" else base
            raw = lambda b: b.predict(X, raw_score=True).reshape(len(X), -1)  # noqa: E731
            flat += _softmax(raw(m["flat"]))
            pf = _softmax(raw(m["family"]))
            p1 = 1 / (1 + np.exp(-raw(m["stellar"]).ravel()))
            h = np.zeros_like(flat)
            h[:, self._agn], h[:, self._tde] = pf[:, 0], pf[:, 2]
            h[:, self._stellar[0]], h[:, self._stellar[1]] = pf[:, 1] * (1 - p1), pf[:, 1] * p1
            h[:, self._sn] = pf[:, [3]] * _softmax(raw(m["sn"]))
            hier += h
        return 0.5 * flat / len(self.members) + 0.5 * hier / len(self.members)

    def decide(self, proba: np.ndarray, alpha: float = 0.1) -> dict:
        """Decision (argmax of log p plus the class offsets) and conformal set of one probability row."""
        p = np.asarray(proba, dtype=float).ravel()
        k = int((np.log(np.clip(p, 1e-9, 1)) + self.offsets).argmax())
        keep = p >= 1 - self.qhat[f"alpha_{alpha}"]
        return dict(label=self.classes[k], probability=float(p[k]),
                    proba={c: float(v) for c, v in zip(self.classes, p)},
                    prediction_set=[c for c, s in zip(self.classes, keep) if s], alpha=alpha)

    def rows(self, candidates: list, cross_matches: dict | None = None, at: list | None = None):
        """Design rows of an object: one per alert in ``at`` (indices in time order, default the
        last alert). Returns (base, context, alert indices, detections)."""
        full = [c for c in candidates if isinstance(c, dict)]
        det = detections(full)
        if len(det) == 0:
            raise ValueError("no usable detection (jd, fid 1-3, magpsf, sigmapsf)")
        order = sorted((c for c in full if math.isfinite(_f(c, "jd")) and math.isfinite(_f(c, "magpsf"))
                        and math.isfinite(_f(c, "sigmapsf")) and int(c.get("fid", 0)) in BANDS),
                       key=lambda c: float(c["jd"]))
        events = event_array(det)
        at = [len(order) - 1] if at is None else list(at)
        base, ctx = [], []
        for k in at:
            meta = meta_vector(order[k], det)
            base.append(base_row(events, meta, k, self.lc_names))
            peak = float(meta[META_COLUMNS.index("peakmag_so_far")])
            ctx.append(context_vector(cross_matches, peak if peak != MISSING else math.nan))
        return np.array(base), np.array(ctx), at, det

    def predict(self, candidate: dict, prv_candidates: list | None = None,
                cross_matches: dict | None = None, alpha: float = 0.1) -> dict:
        """Classify the object at the alert ``candidate``, using the detections up to that alert."""
        jd = float(candidate["jd"])
        earlier = [c for c in prv_candidates or [] if isinstance(c, dict) and math.isfinite(_f(c, "jd"))
                   and _f(c, "jd") < jd and c.get("candid") != candidate.get("candid")]
        base, ctx, _, det = self.rows(earlier + [candidate], cross_matches)
        out = self.decide(self.predict_proba(base, ctx)[0], alpha)
        out.update(n_detections=int(len(det)), days_since_first=float(det[:, 0].max() - det[:, 0].min()),
                   context_columns_filled=int(np.isfinite(ctx[0]).sum()), model=self.card["name"])
        return out

    def predict_object(self, candidates: list, cross_matches: dict | None = None,
                       alpha: float = 0.1, count: int = 16) -> dict:
        """Object-level answer: the mean probability over a grid of the object's alerts, the
        quantity evaluated in the model card. Every record needs the full alert candidate."""
        n = len(detections(candidates))
        at = grid(n, count) or [n - 1]
        base, ctx, at, det = self.rows(candidates, cross_matches, at)
        out = self.decide(self.predict_proba(base, ctx).mean(0), alpha)
        out.update(n_detections=int(len(det)), n_alerts_scored=len(at), model=self.card["name"])
        return out


def default_directory() -> Path:
    return Path(os.environ.get("FLARE_ALERTS_DIR") or MODELS_DIR / "alerts8")


def load(directory: str | Path | None = None) -> AlertClassifier:
    """The alert classifier from ``directory``, ``$FLARE_ALERTS_DIR`` or ``models/alerts8``."""
    d = Path(directory) if directory else default_directory()
    if not (d / "model_card.json").exists():
        raise FileNotFoundError(
            f"no alert bundle in {d}: download flare_alerts8.tar.gz from the FLARE release page, "
            "unpack it and point FLARE_ALERTS_DIR at the folder")
    return AlertClassifier(d)


def fetch_boom(object_id: str) -> dict:
    """The record BOOM keeps for a ZTF object (latest candidate, prv_candidates, cross_matches).
    Needs BOOM_URL and BABAMUL_TOKEN (or BABAMUL_CALTECH_TOKEN) in the environment."""
    import urllib.request
    base = os.environ.get("BOOM_URL", "https://api.kaboom.caltech.edu").rstrip("/")
    token = os.environ.get("BABAMUL_TOKEN") or os.environ.get("BABAMUL_CALTECH_TOKEN")
    if not token:
        raise RuntimeError("set BABAMUL_TOKEN to read alerts from BOOM")
    req = urllib.request.Request(f"{base}/babamul/surveys/ztf/objects/{object_id}",
                                 headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=120) as f:
        d = json.load(f)
    return d.get("data", d)


def classify_boom(object_id: str, clf: AlertClassifier | None = None) -> dict:
    """Fetch an object from BOOM and classify it at its latest alert."""
    rec = fetch_boom(object_id)
    clf = clf or load()
    out = clf.predict(rec["candidate"], rec.get("prv_candidates"), rec.get("cross_matches"))
    out.update(object_id=object_id, candid=rec.get("candid"), jd=float(rec["candidate"]["jd"]))
    return out
