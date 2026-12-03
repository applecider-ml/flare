"""flare.rare: a ranking score for transients outside the six photometric classes, from the BOOM record.

The classifier of FLARE assigns one of six classes (SN_Ia, SN_CC, SLSN, AGN, TDE, CV) and the anomaly layer
flags objects that fit none of them without using labels of rare classes. This module adds a third answer:
a gradient-boosted model trained on spectroscopically classified objects of rare classes (classical novae in
nearby galaxies, LBV outbursts, luminous red novae, intermediate-luminosity red transients, Ca-rich
transients, fast blue optical transients, gamma-ray-burst afterglows) against the six known classes.

Its input is what the BOOM broker keeps for a ZTF object: the alert light curve, the non-detections, the
forced photometry, the alert-packet context, and the cross-matches (NED with distances, Legacy Survey,
PS1, Gaia DR3, WISE, 2MASS, GALEX, DESI, milliquas). The leading feature is the peak absolute magnitude at
the distance of the NED galaxy with the smallest projected offset. No output of the FLARE classifier is used,
so the score is available for any object with a BOOM record.

    from flare import rare
    model = rare.load()                      # $FLARE_RARE_DIR or models/rare
    out = rare.score_boom("ZTF24abcdefg")    # fetches the record, needs BABAMUL_TOKEN
    out["score"], out["known_fraction_above"], out["drivers"]

The model recognises the rare classes it was trained on. A class absent from training is found only through
the distance and timescale features it shares with them; the anomaly layer remains the detector for those.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

BANDS = {"g": 1, "r": 2, "i": 3, 1: 1, 2: 2, 3: 3}
CATEGORICAL = ("peak_band", "legacy_at_position_type", "legacy_galaxy_type", "desi_spectype")
MAX_MAGERR = 0.4


# ---------------------------------------------------------------- small helpers
def _r(x, n=2):
    if x is None or isinstance(x, bool) or not isinstance(x, (int, float, np.floating, np.integer)) or not np.isfinite(x):
        return None
    return round(float(x), n)


def _num(d, k):
    v = d.get(k)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) else None


def _fmag(flux):
    return 22.5 - 2.5 * math.log10(flux) if isinstance(flux, (int, float)) and flux > 0 else None


def _absmag(m, d):
    return None if d is None or d <= 0 or m is None else m - 5 * math.log10(d) - 25


def _near(lst, radius):
    lst = [x for x in (lst or []) if isinstance(x.get("distance_arcsec"), (int, float)) and x["distance_arcsec"] <= radius]
    return min(lst, key=lambda x: x["distance_arcsec"]) if lst else None


_ZG = np.linspace(0, 3, 3001)
_E = 1 / np.sqrt(0.3 * (1 + _ZG) ** 3 + 0.7)
_DC = np.concatenate([[0], np.cumsum(0.5 * (_E[1:] + _E[:-1]) * np.diff(_ZG))]) * 299792.458 / 70


def lumdist_mpc(z):
    """Luminosity distance in a flat cosmology with H0 = 70 and Omega_m = 0.3."""
    return float(np.interp(z, _ZG, _DC) * (1 + z)) if z is not None and 0.0005 < z < 3 else None


def galactic_latitude(ra, dec):
    a, d = math.radians(ra), math.radians(dec)
    ag, dg = math.radians(192.85948), math.radians(27.12825)
    return math.degrees(math.asin(math.sin(d) * math.sin(dg) + math.cos(d) * math.cos(dg) * math.cos(a - ag)))


# ---------------------------------------------------------------- the BOOM record
def reduce_record(record: dict) -> dict:
    """The fields of a BOOM object record that the features use.  Classifications of other models, TNS and
    VSX matches are not read."""
    c = record.get("candidate") or {}
    p = record.get("properties") or {}
    return dict(
        cand={k: c.get(k) for k in ("ra", "dec", "distnr", "magnr", "sharpnr", "sgscore1", "distpsnr1", "srmag1",
                                    "ndethist", "ncovhist", "neargaia", "maggaia")},
        det=[[x.get("jd"), x.get("band"), x.get("magpsf"), x.get("sigmapsf"), x.get("isdiffpos"), x.get("drb"),
              x.get("rb"), x.get("fwhm"), x.get("elong")] for x in record.get("prv_candidates") or []],
        nondet=[[x.get("jd"), x.get("band"), x.get("diffmaglim")] for x in record.get("prv_nondetections") or []],
        fp=[[x.get("jd"), x.get("band"), x.get("psfFlux"), x.get("psfFluxErr"), x.get("magzpsci"), x.get("diffmaglim")]
            for x in record.get("fp_hists") or []],
        props={k: p.get(k) for k in ("star", "stationary", "near_brightstar", "rock")},
        xm={k: v for k, v in (record.get("cross_matches") or {}).items() if k not in ("TNS", "VSX")})


def detections(det) -> np.ndarray:
    """Positive detections as rows (mjd, band 1/2/3, mag, magerr), magerr <= 0.4, sorted by time."""
    rows = []
    for x in det or []:
        jd, band, mag, err, pos = x[0], x[1], x[2], x[3], x[4]
        if pos is False or band not in BANDS:
            continue
        if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in (jd, mag, err)) or not 0 < err <= MAX_MAGERR:
            continue
        rows.append((jd - 2400000.5, BANDS[band], mag, err))
    a = np.array(sorted(rows), float).reshape(-1, 4)
    return a


def nightly(rows: np.ndarray) -> np.ndarray:
    """Inverse-variance average per band and night."""
    out = []
    for b in np.unique(rows[:, 1]):
        q0 = rows[rows[:, 1] == b]
        night = np.floor(q0[:, 0] + 0.2)
        for nn in np.unique(night):
            q = q0[night == nn]
            w = 1 / np.maximum(q[:, 3], 0.02) ** 2
            out.append([np.average(q[:, 0], weights=w), b, np.average(q[:, 2], weights=w), max(1 / math.sqrt(w.sum()), 0.03)])
    out = np.array(out).reshape(-1, 4)
    return out[np.argsort(out[:, 0])]


# ---------------------------------------------------------------- features
def light_curve_features(rows: np.ndarray):
    f = {}
    nb = nightly(rows)
    f["n_det"] = int(len(rows))
    f["n_nights"] = int(len(np.unique(np.floor(rows[:, 0] + 0.2))))
    for b, nm in ((1, "g"), (2, "r"), (3, "i")):
        f[f"n_{nm}"] = int((rows[:, 1] == b).sum())
    i = int(np.argmin(nb[:, 2]))
    tp, bp, mp = nb[i, 0], nb[i, 1], nb[i, 2]
    f["peak_mag"] = _r(mp)
    f["peak_band"] = {1: "g", 2: "r", 3: "i"}[int(bp)]
    f["duration_days"] = _r(nb[-1, 0] - nb[0, 0], 1)
    f["rise_days"] = _r(tp - nb[0, 0], 1)
    f["fade_days"] = _r(nb[-1, 0] - tp, 1)
    f["first_mag"] = _r(nb[0, 2])
    f["last_mag"] = _r(nb[-1, 2])
    f["peak_is_first_night"] = bool(tp - nb[0, 0] < 0.5)
    f["peak_is_last_night"] = bool(nb[-1, 0] - tp < 0.5)
    q = nb[nb[:, 1] == bp]
    pre, post = q[q[:, 0] < tp - 0.5], q[q[:, 0] > tp + 0.5]
    if len(pre):
        f["rise_rate_mag_per_day"] = _r((pre[0, 2] - mp) / (tp - pre[0, 0]), 3)
    if len(post):
        f["mean_decline_mag_per_day"] = _r((post[-1, 2] - mp) / (post[-1, 0] - tp), 3)
        dt, dm = post[:, 0] - tp, post[:, 2] - mp
        sg = np.hypot(post[:, 3], q[q[:, 0] == tp][0, 3] if (q[:, 0] == tp).any() else 0.05)
        ok = dm > 3 * sg
        if (ok & (dm >= 0.75)).any():
            f["t_half_days"] = _r(dt[ok & (dm >= 0.75)].min(), 1)
        if (ok & (dm >= 0.3)).any():
            f["max_decline_mag_per_day"] = _r((dm[ok & (dm >= 0.3)] / dt[ok & (dm >= 0.3)]).max(), 3)
        tt, mm = np.concatenate([[tp], post[:, 0]]), np.concatenate([[mp], post[:, 2]])
        for n in (5, 10, 20, 40):
            if tt[-1] >= tp + n:
                f[f"decline_{n}d_mag"] = _r(float(np.interp(tp + n, tt, mm)) - mp)
    gg, rr = nb[nb[:, 1] == 1], nb[nb[:, 1] == 2]
    cols = []
    for a in gg:
        if len(rr):
            j = int(np.argmin(np.abs(rr[:, 0] - a[0])))
            if abs(rr[j, 0] - a[0]) <= 1.5:
                cols.append((0.5 * (a[0] + rr[j, 0]), a[2] - rr[j, 2]))
    if cols:
        cols.sort()
        k = int(np.argmin([abs(c[0] - tp) for c in cols]))
        f["g_r_near_peak"], f["g_r_first"], f["g_r_last"] = _r(cols[k][1]), _r(cols[0][1]), _r(cols[-1][1])
        f["g_r_days_from_peak"] = _r(cols[k][0] - tp, 1)
        f["n_colour_epochs"] = len(cols)
        if cols[-1][0] - cols[0][0] >= 3:
            f["g_r_change_per_day"] = _r((cols[-1][1] - cols[0][1]) / (cols[-1][0] - cols[0][0]), 3)
    return f, nb, float(mp)


def broker_features(v: dict, nb: np.ndarray, pk: float) -> dict:
    f = {}
    jd0 = nb[0, 0] + 2400000.5
    c = v.get("cand") or {}
    nd = [x for x in v.get("nondet") or [] if x[0] and x[2] and x[0] < jd0 - 0.01]
    f["n_nondet_before"] = len(nd)
    if nd:
        last = max(nd, key=lambda x: x[0])
        f["last_nondet_days_before"] = _r(jd0 - last[0], 2)
        f["last_nondet_limit_mag"] = _r(last[2], 1)
        if last[2] > nb[0, 2] and jd0 - last[0] > 0.02:
            f["rise_lower_limit_mag_per_day"] = _r((last[2] - nb[0, 2]) / (jd0 - last[0]), 2)
    fp = v.get("fp") or []
    f["forced_phot_available"] = bool(fp)
    if fp:
        pre = [x for x in fp if x[0] and x[2] is not None and x[3] and x[0] < jd0 - 1]
        sg = [x for x in pre if x[2] / x[3] >= 3 and x[2] > 0]
        f["fp_n_before"], f["fp_n_3sigma_before"] = len(pre), len(sg)
        f["fp_n_3sigma_30d_before"] = int(sum(jd0 - x[0] > 30 for x in sg))
        if sg:
            f["fp_earliest_3sigma_days_before"] = _r(max(jd0 - x[0] for x in sg), 1)
        post = [x for x in fp if x[0] and x[2] is not None and x[3] and x[0] > nb[-1, 0] + 2400000.5 + 1]
        f["fp_n_3sigma_after_last_detection"] = int(sum(x[2] / x[3] >= 3 and x[2] > 0 for x in post))
    det = [x for x in v.get("det") or [] if x[0]]
    if det:
        jd = [x[0] for x in det]
        f["alert_n"] = len(det)
        f["alert_span_days"] = _r(max(jd) - min(jd), 1)
        f["alert_n_negative"] = int(sum(x[4] is False for x in det))
        d0 = min(det, key=lambda x: x[0])
        f["drb_first_alert"] = _r(d0[5], 3)
        drb = [x[5] for x in det if isinstance(x[5], (int, float))]
        if drb:
            f["drb_median"], f["drb_min"] = _r(float(np.median(drb)), 3), _r(min(drb), 3)
        fw = [x[7] for x in det if isinstance(x[7], (int, float)) and x[7] > 0]
        if fw:
            f["fwhm_median_pix"] = _r(float(np.median(fw)), 2)
    for k, nm in (("distnr", "ref_source_dist_arcsec"), ("magnr", "ref_source_mag"), ("sharpnr", "ref_source_sharpness"),
                  ("sgscore1", "ps1_star_galaxy_score"), ("distpsnr1", "ps1_nearest_dist_arcsec"), ("srmag1", "ps1_nearest_r_mag"),
                  ("ndethist", "n_alert_history"), ("ncovhist", "n_field_visits"), ("neargaia", "gaia_nearest_dist_arcsec"),
                  ("maggaia", "gaia_nearest_mag")):
        x = _num(c, k)
        if x is not None and x > -900:
            f[nm] = _r(x)
    if f.get("ref_source_dist_arcsec") is not None and f["ref_source_dist_arcsec"] <= 1.5 and f.get("ref_source_mag"):
        f["amplitude_over_ref_mag"] = _r(f["ref_source_mag"] - pk)
    p = v.get("props") or {}
    for k in ("star", "stationary", "near_brightstar", "rock"):
        if isinstance(p.get(k), bool):
            f[f"flag_{k}"] = p[k]
    ra, dec = _num(c, "ra"), _num(c, "dec")
    if ra is not None and dec is not None:
        f["abs_galactic_latitude_deg"] = int(round(abs(galactic_latitude(ra, dec))))
    return f


def crossmatch_features(x: dict | None, pk: float) -> dict:
    f = {}
    x = x or {}
    hosts = []
    for h in x.get("NED") or []:
        d, sep, diam, ms = _num(h, "DistMpc"), _num(h, "distance_arcsec"), _num(h, "Diam"), _num(h, "Mstar")
        if not d or d <= 0 or sep is None:
            continue
        hosts.append(dict(d=d, sep=sep, kpc=sep * d * 1000 / 206265, rad=sep / (diam / 2) if diam and diam > 0 else None,
                          lm=math.log10(ms) if ms and ms > 0 else None, zind=h.get("DistMpc_method") == "zIndependent",
                          M=_absmag(pk, d)))
    f["ned_n_galaxies"] = len(hosts)
    f["ned_on_disc"] = False
    if hosts:
        f["ned_min_distance_mpc"] = _r(min(h["d"] for h in hosts))
        hn = min(hosts, key=lambda h: h["kpc"])
        for k, nm, n in (("d", "distance_mpc", 2), ("kpc", "offset_kpc", 2), ("rad", "offset_radii", 2), ("sep", "sep_arcsec", 1),
                         ("lm", "log_stellar_mass", 1), ("M", "M_peak", 1)):
            f[f"ned_nearest_{nm}"] = _r(hn[k], n)
        f["ned_nearest_distance_is_redshift_independent"] = hn["zind"]
        ok = sorted([h for h in hosts if h["rad"] is not None and h["rad"] <= 1.5 and h["kpc"] <= 30], key=lambda h: (h["rad"], h["kpc"]))
        f["ned_on_disc"] = bool(ok)
        if ok:
            h = ok[0]
            for k, nm, n in (("d", "distance_mpc", 2), ("kpc", "offset_kpc", 2), ("rad", "offset_radii", 2),
                             ("lm", "log_stellar_mass", 1), ("M", "M_peak", 1)):
                f[f"ned_disc_{nm}"] = _r(h[k], n)
            f["ned_disc_distance_is_redshift_independent"] = h["zind"]
    ls = [s for s in (x.get("LSDR10") or x.get("LSDR9") or []) if s.get("objtype") != "DUP" and isinstance(s.get("distance_arcsec"), (int, float))]
    f["legacy_in_footprint"] = bool(ls)
    s = _near(ls, 1.5)
    if s:
        f["legacy_at_position_type"] = s.get("objtype")
        mr = _fmag(s.get("flux_r"))
        f["legacy_at_position_r_mag"] = _r(mr, 1)
        if mr:
            f["amplitude_over_legacy_mag"] = _r(mr - pk)
    gal = [s for s in ls if s.get("objtype") not in ("PSF", None) and s["distance_arcsec"] <= 30]
    if gal:
        def dlr(s):
            return s["distance_arcsec"] / max(_num(s, "shape_r") or 0.5, 0.5)
        s = min(gal, key=dlr)
        f["legacy_galaxy_sep_arcsec"] = _r(s["distance_arcsec"], 1)
        f["legacy_galaxy_offset_in_half_light_radii"] = _r(dlr(s), 1)
        f["legacy_galaxy_type"] = s.get("objtype")
        mg, mr, mz, w1, w2 = (_fmag(s.get(k)) for k in ("flux_g", "flux_r", "flux_z", "flux_w1", "flux_w2"))
        f["legacy_galaxy_r_mag"] = _r(mr, 1)
        if mg and mr:
            f["legacy_galaxy_g_r"] = _r(mg - mr)
        if mr and mz:
            f["legacy_galaxy_r_z"] = _r(mr - mz)
        if w1 and w2:
            f["legacy_galaxy_w1_w2"] = _r(w1 - w2)
        zp, zs, ze = _num(s, "z_phot_median"), _num(s, "z_spec"), _num(s, "z_phot_std")
        if zp is not None and zp > 0:
            f["legacy_galaxy_photoz"], f["legacy_galaxy_photoz_err"] = _r(zp, 3), _r(ze, 3)
            f["M_peak_at_photoz"] = _r(_absmag(pk, lumdist_mpc(zp)), 1)
        if zs is not None and zs > 0:
            f["legacy_galaxy_specz"] = _r(zs, 4)
            f["M_peak_at_specz"] = _r(_absmag(pk, lumdist_mpc(zs)), 1)
    d = _near([s for s in x.get("DESI_DR1") or [] if not s.get("zwarn")], 10)
    if d and _num(d, "z") is not None and d["z"] > 0:
        f["desi_z"], f["desi_sep_arcsec"], f["desi_spectype"] = _r(d["z"], 4), _r(d["distance_arcsec"], 1), d.get("spectype")
        f["M_peak_at_desi_z"] = _r(_absmag(pk, lumdist_mpc(d["z"])), 1)
    dw = _near(x.get("DESI_DR1_dwarfs"), 30)
    if dw:
        f["desi_dwarf_sep_arcsec"] = _r(dw["distance_arcsec"], 1)
        f["desi_dwarf_log_mass"] = _r(_num(dw, "log_mstar_m24"), 1)
        f["M_peak_at_desi_dwarf"] = _r(_absmag(pk, _num(dw, "lumi_dist_mpc")), 1)
    ga = _near(x.get("Gaia_DR3"), 1.5)
    f["gaia_at_position"] = bool(ga)
    if ga:
        f["gaia_g_mag"] = _r(_num(ga, "phot_g_mean_mag"), 1)
        plx, pe, pm = _num(ga, "parallax"), _num(ga, "parallax_error"), _num(ga, "pm")
        if plx is not None and pe:
            f["gaia_parallax_snr"] = _r(plx / pe, 1)
        if pm is not None:
            f["gaia_proper_motion_mas_yr"] = _r(pm, 1)
        bp, rp = _num(ga, "phot_bp_mean_mag"), _num(ga, "phot_rp_mean_mag")
        if bp and rp:
            f["gaia_bp_rp"] = _r(bp - rp)
        if f.get("gaia_g_mag"):
            f["amplitude_over_gaia_mag"] = _r(f["gaia_g_mag"] - pk)
    p1 = _near(x.get("PS1_DR2"), 1.5)
    f["ps1_at_position"] = bool(p1)
    if p1:
        mr = _num(p1, "rMeanPSFMag")
        if mr and mr > 0:
            f["ps1_r_psf_mag"], f["amplitude_over_ps1_mag"] = _r(mr, 1), _r(mr - pk)
    w = _near(x.get("CatWISE2020"), 3) or _near(x.get("AllWISE"), 3)
    if w:
        w1, w2 = _num(w, "w1mpro"), _num(w, "w2mpro")
        f["wise_w1_mag"] = _r(w1, 1)
        if w1 and w2:
            f["wise_w1_w2"] = _r(w1 - w2)
    gx = _near(x.get("GALEX"), 5)
    if gx and _num(gx, "nuv_mag") and gx["nuv_mag"] > 0:
        f["galex_nuv_mag"] = _r(gx["nuv_mag"], 1)
    tm = _near(x.get("2MASS_PSC"), 2)
    if tm and _num(tm, "k_m"):
        f["twomass_k_mag"] = _r(tm["k_m"], 1)
    f["milliquas_at_position"] = bool(_near(x.get("milliquas_v8"), 2))
    return f


def features(reduced: dict) -> dict | None:
    """Feature dictionary of one object from its reduced BOOM record; None when it has no usable detection."""
    rows = detections(reduced.get("det"))
    if not len(rows):
        return None
    f, nb, pk = light_curve_features(rows)
    f.update(broker_features(reduced, nb, pk))
    f.update(crossmatch_features(reduced.get("xm"), pk))
    return {k: v for k, v in f.items() if v is not None}


# ---------------------------------------------------------------- model
def vector(f: dict, names: list, categories: dict) -> np.ndarray:
    """Numeric row in the order of ``names``; booleans as 0/1, text through the stored category codes, missing as NaN."""
    out = np.full(len(names), np.nan)
    for i, k in enumerate(names):
        v = f.get(k)
        if v is None:
            continue
        if k in categories:
            out[i] = categories[k].get(v, np.nan)
        else:
            out[i] = float(v)
    return out


class RareModel:
    """Mean of several LightGBM boosters; ``known_scores`` are held-out scores of known-class objects, used to
    express a score as the fraction of known objects that score at least as high."""

    def __init__(self, directory: str | Path):
        import lightgbm as lgb
        d = Path(directory)
        self.meta = json.loads((d / "rare_meta.json").read_text())
        self.names = self.meta["features"]
        self.categories = self.meta["categories"]
        self.boosters = [lgb.Booster(model_file=str(p)) for p in sorted(d.glob("rare_model_*.txt"))]
        if not self.boosters:
            raise FileNotFoundError(f"no rare_model_*.txt in {d}")
        self.known_scores = np.sort(np.asarray(self.meta["known_scores"], float))

    def score_features(self, f: dict, n_drivers: int = 5) -> dict:
        x = vector(f, self.names, self.categories)[None, :]
        s = float(np.mean([b.predict(x)[0] for b in self.boosters]))
        above = float(1 - np.searchsorted(self.known_scores, s, side="left") / len(self.known_scores))
        contrib = np.mean([b.predict(x, pred_contrib=True)[0][:-1] for b in self.boosters], axis=0)
        order = np.argsort(-np.abs(contrib))[:n_drivers]
        return dict(score=round(s, 4), known_fraction_above=round(above, 4),
                    flags={k: bool(s >= t) for k, t in self.meta["thresholds"].items()},
                    drivers=[dict(feature=self.names[i], value=f.get(self.names[i]), contribution=round(float(contrib[i]), 3)) for i in order],
                    n_detections=f.get("n_det"), peak_mag=f.get("peak_mag"),
                    M_peak_nearest_galaxy=f.get("ned_nearest_M_peak"), nearest_galaxy_mpc=f.get("ned_nearest_distance_mpc"))

    def score_record(self, record: dict) -> dict:
        f = features(reduce_record(record))
        if f is None:
            return dict(status="no detections")
        out = self.score_features(f)
        out["status"] = "ok"
        return out


def default_directory() -> Path:
    return Path(os.environ.get("FLARE_RARE_DIR") or Path(__file__).resolve().parent.parent / "models" / "rare")


def load(directory: str | Path | None = None) -> RareModel:
    d = Path(directory) if directory else default_directory()
    if not (d / "rare_meta.json").exists():
        raise FileNotFoundError(f"no rare-class model in {d}: download flare_rare.tar.gz from the FLARE release page, "
                                "unpack it and point FLARE_RARE_DIR at the folder")
    return RareModel(d)


def score_boom(object_id: str, model: RareModel | None = None) -> dict:
    """Fetch an object from BOOM and score it."""
    from .alerts import fetch_boom
    rec = fetch_boom(object_id)
    out = (model or load()).score_record(rec)
    out["object_id"] = object_id
    return out
