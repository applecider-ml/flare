"""SkyPortal analysis-service adapter: the science half of a FLARE analysis job.

`analyze()` takes detections already parsed from a SkyPortal photometry payload
(mjd, fid, mag, magerr), the source redshift if SkyPortal has one, and the
service parameters, and returns the dictionary a SkyPortal analysis callback
carries: results, flat annotations, plot files. The thin bridge that lives in
skyportal/osg-skyportal-plugin only parses the payload and calls this, so the
logic is versioned here with the models it uses.

Parameters (all optional): horizon_days (100), context ("live" | "none"),
base_rate (0.0326), agent (False; LLM triage through applecider-agents, needs
ANTHROPIC_API_KEY), plot (True), forecast (True), reconstruction (True; GP curve over the
observed data, drawn with the forecast as one model light curve), pe (True; SALT3 t0, mB, x1, c
when the 90% set at the estimation day is exactly {SN_Ia}; "force" for a source already
confirmed as SN Ia), pe_horizon (5, 10 or 20), redshift, ra, dec, alerts (False; the alert-level
classifier of flare.alerts on the latest alert of the object: eight classes from the alert values,
the alert light curve and the BOOM cross matches; the record comes from analysis_parameters
alert_data when the bridge stages it, otherwise from BOOM with BABAMUL_TOKEN), rare (False; the score of flare.rare
for classes outside the six, from the same BOOM record).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

DEFAULTS = {"horizon_days": 100.0, "context": "live", "base_rate": 0.0326, "agent": False, "plot": True, "min_snr": 3.0}

# FLARE's six classes -> the nearest label in SkyPortal's Sitewide Taxonomy (core
# collapse has no umbrella node there, Type II is the modal subtype; SLSN exists
# only as subtypes). Rows carry ml=True and a FLARE origin so they render as
# their own set, apart from other classifiers and from human labels.
SKYPORTAL_TAXONOMY = "Sitewide Taxonomy"
SKYPORTAL_ORIGIN = "FLARE"
FLARE_TO_TAXONOMY = {"SN_Ia": "Ia", "SN_CC": "Type II", "SLSN": "Ic-SLSN", "AGN": "AGN",
                     "TDE": "Tidal Disruption Event", "CV": "Cataclysmic", "SN": "Supernova"}


def _to_float(value):
    if value in (None, "", "None", "nan", "NaN"):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def resolve_coords(params: dict, resource_id: str):
    """ra/dec from analysis_parameters, else looked up by ZTF name (ALeRCE)."""
    ra, dec = _to_float(params.get("ra")), _to_float(params.get("dec"))
    if ra is not None and dec is not None:
        return ra, dec
    if str(resource_id).startswith("ZTF"):
        try:
            from .fetch import coords
            c = coords(resource_id)
            if c:
                return float(c[0]), float(c[1])
        except Exception:  # noqa: BLE001 — coordinates are optional; context degrades to NaN
            pass
    return None


def feature_frame(events, context: dict, z):
    """160 light-curve features from the truncated rows + the external columns
    the classifier was trained with; M_pseudo from the observed peak and z."""
    import numpy as np
    import pandas as pd
    from . import data as D
    from .config import BTS6
    from .context import m_pseudo
    from .features import extract_from_array

    peak = float(23.9 - 2.5 * events[:, D.COL["logflux"]].max())
    ctx = {k: v for k, v in (context or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
    ctx.pop("M_pseudo", None)
    zz = z if z is not None else ctx.get("z_phot")
    ctx["M_pseudo"] = m_pseudo(peak, zz) if zz is not None and zz > 0 else np.nan
    row = extract_from_array(events)
    row.update({k: ctx.get(k, np.nan) for k in BTS6.external_cols})
    return pd.DataFrame([row]), peak, ctx


PHASE_BINS = ((7.5, 5), (15.0, 10), (35.0, 20))   # light-curve span upper bound (days) -> early model horizon
_CLASSIFIERS: dict = {}


def phase_horizon(span_days: float):
    """Which classifier sees this light curve: the 5, 10 or 20 day model (midpoint bins on the
    span of the detections) or None for the full-curve model above 35 days. The full-curve
    model applied to early inputs is what the Fritz audit of 2026-10-05 found wanting: on the
    paired benchmark at day 5 it has macro F1 0.42 and set coverage 0.49 against 0.63 and 0.90
    for the day-5 model, and it calls 5% of the supernovae CV against 0.2%."""
    for upper, h in PHASE_BINS:
        if span_days < upper:
            return h
    return None


def _classifier(horizon):
    """The full-curve classifier (horizon None) or an early one; an early classifier gets the
    full-curve AD booster plus its own phase anomaly calibration when early/h{h}/anomaly_calibration.json
    ships (energies of the validation split and of the rarities truncated at that horizon)."""
    if horizon not in _CLASSIFIERS:
        import json
        from . import load_classifier
        from .config import BTS6
        clf = load_classifier("bts6", horizon_days=horizon)
        if horizon is not None:
            import lightgbm as lgb
            full = _classifier(None)
            root = Path(BTS6.model_paths["top"]).parent / "early" / f"h{int(horizon)}"
            # the phase's own AD booster where it beat the full-curve one (day 5), else the full-curve booster
            clf.ad_space = lgb.Booster(model_file=str(root / "ad_space.txt")) if (root / "ad_space.txt").exists() else getattr(full, "ad_space", None)
            cal = root / "anomaly_calibration.json"
            clf.anomaly_cal = json.loads(cal.read_text()) if cal.exists() else None
        from .venn_abers import load_table
        from . import consensus
        root = Path(BTS6.model_paths["top"]).parent
        mdir = root if horizon is None else root / "early" / f"h{int(horizon)}"
        clf.va_table = load_table(mdir / "venn_abers.json")
        # blind consensus over the LUNA scorers, calibrated at this phase (None without luna-ood)
        clf.consensus = consensus.load(mdir)
        _CLASSIFIERS[horizon] = clf
    return _CLASSIFIERS[horizon]


def classify(X, base_rate: float, horizon=None) -> dict:
    """Probabilities, conformal set and p-values from the phase-matched classifier. The anomaly
    alarm comes from the phase-matched blind consensus when it ships (flare.consensus), at
    false-alarm rates of 1%, 5% and 10%; otherwise from the energy and its known population."""
    import numpy as np
    from .config import BTS6

    full = _classifier(None)
    clf = full if horizon is None else _classifier(horizon)
    Xc = X.reindex(columns=clf.feature_names)
    P = clf.predict_proba(Xc)[0]
    pv = clf.p_values(Xc)[0]
    sets = clf.prediction_sets(Xc, alpha=BTS6.alpha)[0]
    scorer = clf if getattr(clf, "anomaly_cal", None) else full      # phase calibration when shipped
    an = scorer.anomaly_probability(X.reindex(columns=full.feature_names), base_rate=base_rate)[0]
    known = np.asarray(scorer.anomaly_cal["known_energies"], dtype=float)
    calibrated = scorer is full and horizon is None or scorer is clf
    cons = None
    booster = getattr(clf, "ad_space", None) or getattr(full, "ad_space", None)
    if getattr(clf, "consensus", None) is not None and booster is not None:
        cons = clf.consensus.score(X.reindex(columns=full.feature_names), booster)[0]
    review = None
    if cons is not None:
        alarm_p, alarms = cons["p_value"], cons["alarms"]
        if horizon is None and cons.get("scores"):
            # review priority from operator confirmations (flare.review); the alarm stays blind
            from . import review as RV
            rc = RV.load(Path(BTS6.model_paths["top"]).parent)
            review = rc.score(cons["scores"]) if rc is not None else None
    else:       # energy: the conformal novelty p-value against its known population
        alarm_p = float(an.get("novelty_p", float("nan")))
        alarms = {a: bool(alarm_p <= a) for a in (0.01, 0.05, 0.10)}
    # the classifier's own rule (hierarchy with the tuned SLSN branch threshold), the same one every
    # evaluation uses; the argmax of the six probabilities can differ from it inside SN_CC+
    label = str(clf.predict(Xc)[0])
    order = np.argsort(pv)[::-1]
    n_cal_label = len(clf.cal_scores[label]) if getattr(clf, "cal_scores", None) else None
    va = None
    if getattr(clf, "va_table", None):
        # Venn-Abers interval for every class: [p0, p1] around the class probability, wider where
        # few calibration objects resemble this one (flare.venn_abers)
        from .venn_abers import intervals
        L, U, _ = intervals(P[None, :], clf.va_table, BTS6.classes)
        va = {c: [round(float(lo), 4), round(float(hi), 4)] for c, lo, hi in zip(BTS6.classes, L[0], U[0])}
    cov = (getattr(clf, "coverage", None) or {}).get(label)
    return {
        "predicted": label,
        # the four numbers a conformal output needs (paper, Sec. conformal): the nominal level, the coverage
        # measured for the predicted class with its binomial uncertainty, credibility and confidence
        "nominal_coverage": 1 - BTS6.alpha,
        "coverage_of_predicted": None if cov is None else round(float(cov), 3),
        "coverage_of_predicted_err": None if cov is None or not n_cal_label else round(float((cov * (1 - cov) / n_cal_label) ** .5), 3),
        "confidence": round(float(1 - pv[order[1]]), 4),
        "p_value_floor": None if not n_cal_label else round(1 / (n_cal_label + 1), 4),
        "model": "bts6" if horizon is None else f"bts6_h{horizon}",
        "model_horizon_days": 100 if horizon is None else horizon,
        "probabilities": {c: round(float(p), 4) for c, p in zip(BTS6.classes, P)},
        "probability_intervals": va,
        "prediction_set": list(sets),
        "alpha": BTS6.alpha,
        "p_values": {c: round(float(p), 4) for c, p in zip(BTS6.classes, pv)},
        "credibility": round(float(pv.max()), 4),
        "argmax_excluded_from_set": label not in sets,
        "anomaly": {
            "energy": round(float(an["energy"]), 4),
            "energy_percentile": round(float(an.get("energy_percentile", float("nan"))), 2),
            "novelty_p": round(float(an.get("novelty_p", float("nan"))), 4),
            "likelihood_ratio": round(float(an["likelihood_ratio"]), 3),
            "p_anomaly": round(float(an["p_anomaly"]), 4),
            "base_rate": base_rate,
            "threshold_1pct_far": round(float(np.percentile(known, 99)), 4),
            "above_1pct_far": bool(an["energy"] > np.percentile(known, 99)),
            # calibrated: the percentile, novelty p and 1% FAR threshold refer to a known population at
            # the same phase (full curves, or the validation split truncated at the model's horizon);
            # without a phase calibration the full-curve numbers are reported for the record only
            "calibrated": bool(calibrated or cons is not None),
            "calibration": ("full" if horizon is None else f"h{horizon}") if cons is not None
                           else ("full" if scorer is full else f"h{horizon}"),
            # the alarm: blind consensus when shipped, else energy; p is its conformal p-value and
            # alarm_far the smallest false-alarm rate (1%, 5%, 10%) at which the object is flagged
            "alarm_score": "consensus" if cons is not None else "energy",
            "consensus": None if cons is None else round(cons["consensus"], 4),
            # True when the p-value compares the object with known objects of a similar number of detections
            "ndet_calibrated": bool(cons is not None and cons.get("ndet_group") is not None),
            "alarm_p": round(float(alarm_p), 4),
            "alarms": {f"{100 * a:g}%": v for a, v in alarms.items()},
            "alarm_far": min((a for a, v in alarms.items() if v), default=None),
            # supervised review priority (full-curve model, once confirmations from several families exist)
            "review": review,
        },
    }


SN_CLASSES = ("SN_Ia", "SN_CC", "SLSN")


def coarse_label(cls: dict):
    """'SN' when the 90% set has two or more members that are all supernova types: the
    headline then says supernova with the type unresolved, instead of nothing."""
    st = cls["prediction_set"]
    return "SN" if len(st) >= 2 and all(c in SN_CLASSES for c in st) else None


HOST_MISMATCH = {"host_sep_max": 5.0, "host_ext_min": 0.3, "point_sep_max": 1.5, "point_ext_max": 0.3}


def host_mismatch(cls: dict, ctx: dict) -> bool:
    """A CV call on an extended host (PS1 iPSF - iKron > 0.3 within 5 arcsec) with no point
    source within 1.5 arcsec underneath. On the BTS benchmark this configuration holds for
    1.3% of the CVs and 41% of the supernovae, so a CV label there is almost always a fast
    extragalactic transient that the six-class taxonomy has no name for (ZTF26abydsbe, 2026-10)."""
    if cls.get("predicted") != "CV":
        return False
    h = HOST_MISMATCH
    sep, ext = ctx.get("host_sep"), ctx.get("host_ext")
    if sep is None or ext is None or not (sep < h["host_sep_max"] and ext > h["host_ext_min"]):
        return False
    nsep, next_ = ctx.get("near_sep"), ctx.get("near_ext")
    point_under = (nsep is not None and nsep < h["point_sep_max"]
                   and next_ is not None and abs(next_) < h["point_ext_max"])
    return not point_under


MIN_DETECTIONS = 3            # below this nothing is said (insufficient_data)
LIFETIME_ALARM_LEVEL = "1 per week"   # the level of flare.lifetime that sends an object to anomaly review
ANOMALY_MIN_DETECTIONS = 8    # alarm gate when the p-value has one reference for every detection count
# The day-5/10/20 alarms compare an alert only with known objects of a similar number of detections,
# so their gate is MIN_DETECTIONS: on Fritz sources outside the benchmark with 3-7 detections the 1%
# alarm fires on 1.5% of known-class objects, and the 8-detection gate dropped 6 of the 7 GRB/FBOT
# and 7 of the 18 novae it flagged (bts_dataset/results/holdout_fritz_20261018/report_v2.txt).


def rule_verdict(cls: dict, ctx: dict, n_det: int, n_g: int | None = None, n_r: int | None = None) -> dict:
    """The deterministic triage baseline. A headline class is reported only for a singleton
    conformal set (ordinary / needs_spectrum); a set of two or more is `ambiguous`; the
    CV label on an extended host is `host_mismatch`; insufficient_data below MIN_DETECTIONS.
    The 1% FAR alarm (consensus when shipped, else energy) counts only when it is calibrated
    at the model's phase and the object has ANOMALY_MIN_DETECTIONS, or MIN_DETECTIONS when the
    alarm is calibrated per number of detections (the day-5/10/20 consensus)."""
    a = cls["anomaly"]
    at_1pct = (a.get("alarms") or {}).get("1%", a["above_1pct_far"])
    gate = MIN_DETECTIONS if a.get("ndet_calibrated") else ANOMALY_MIN_DETECTIONS
    alarm = bool(a.get("calibrated", True)) and n_det >= gate and bool(at_1pct)
    life = a.get("lifetime")
    if life is not None:
        # the service re-analyses a source at every detection: with the lifetime reference shipped, the
        # alarm is the false-alarm rate per unit time (flare.lifetime), at the level LIFETIME_ALARM_LEVEL
        alarm = bool(life["levels"].get(LIFETIME_ALARM_LEVEL)) and n_det >= MIN_DETECTIONS
    stellar = (ctx.get("parallax_over_error") or 0) > 3 or (ctx.get("pm_over_error") or 0) > 3
    nuclear = ctx.get("host_sep") is not None and ctx["host_sep"] < 0.5
    singleton = len(cls["prediction_set"]) == 1
    if n_det < MIN_DETECTIONS:
        v, p = "insufficient_data", 0
    elif stellar:
        v, p = "likely_stellar_or_agn", 1 if alarm else 0
    elif host_mismatch(cls, ctx):
        v, p = "host_mismatch", 2
    elif alarm or cls["argmax_excluded_from_set"] or cls["credibility"] < 0.1:
        v, p = "anomaly_review", 1
    elif (cls["predicted"] in ("SLSN", "TDE") and singleton) or ("TDE" in cls["prediction_set"] and nuclear and len(cls["prediction_set"]) <= 2):
        v, p = "needs_spectrum", 2
    elif not singleton:
        v, p = "ambiguous", 0
    else:
        v, p = "ordinary", 0
    return {"verdict": v, "priority": p, "source": "rules"}


def agent_verdict(resource_id: str, events, ctx: dict, X, peak, horizon_days: float) -> dict | None:
    """LLM triage through applecider-agents (the FLARE agent), seeded with this payload so nothing
    is re-fetched. Returns None when the package or the key is absent (the caller keeps the rule
    verdict). X and peak are recomputed by the agent's tools from the same events and context."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        from applecider_agents.core import data as agent_data, loop
    except ImportError:
        return None
    agent_data.seed(resource_id, events, {**ctx, "_source": "skyportal"})
    rep = loop.triage("flare", resource_id, horizon_days=horizon_days)
    out = rep.model_dump()
    out["source"] = "agent"
    return out


def plot_lightcurve(events, cls: dict, resource_id: str, outdir: Path) -> list[str]:
    """One PNG: the light curve with the class probabilities in the corner."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from . import data as D
    except ImportError:
        return []
    bands = D.reconstruct_bands(events)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for b, c in (("g", "#2a9d8f"), ("r", "#e76f51"), ("i", "#8d5a97")):
        if b in bands:
            lc = bands[b]
            ax.errorbar(lc.t, 23.9 - 2.5 * lc.logflux, yerr=2.5 * lc.logflux_err, fmt="o", ms=3, color=c, label=b)
    ax.invert_yaxis(); ax.set_xlabel("days from first detection"); ax.set_ylabel("mag"); ax.legend(loc="upper right", fontsize=8)
    txt = "\n".join(f"{k} {v:.2f}" for k, v in sorted(cls["probabilities"].items(), key=lambda kv: -kv[1])[:3])
    ax.text(0.02, 0.05, f"FLARE: {cls['predicted'] or 'no class (' + str(cls.get('predicted_if_forced')) + ')'}  set {{{'|'.join(cls['prediction_set'])}}}\n{txt}\nanomaly p {cls['anomaly'].get('alarm_p', cls['anomaly']['novelty_p'])} ({cls['anomaly'].get('alarm_score', 'energy')})",
            transform=ax.transAxes, fontsize=8, va="bottom", family="monospace")
    ax.set_title(resource_id, fontsize=10)
    path = outdir / f"{resource_id}_flare.png"
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return [str(path)]


def annotations_for(cls: dict, verdict: dict, pe: dict | None = None, next_obs: dict | None = None) -> dict:
    """Flat annotation dict (human-readable summary numbers + the probability vector)."""
    a = cls["anomaly"]
    top = max(cls["probabilities"], key=cls["probabilities"].get)
    iv = (cls.get("probability_intervals") or {}).get(top)
    out = {**{f"flare_p_{k}": v for k, v in cls["probabilities"].items()},
        "flare_class": cls["predicted"],
        "flare_model": cls.get("model"),
        "flare_p_max": max(cls["probabilities"].values()),
        # Venn-Abers interval of the most probable class (flare_p_max): lower and upper probability
        "flare_p_low": iv[0] if iv else None,
        "flare_p_high": iv[1] if iv else None,
        "flare_set": "|".join(cls["prediction_set"]),
        "flare_credibility": cls["credibility"],
        "flare_confidence": cls.get("confidence"),
        "flare_coverage": cls.get("coverage_of_predicted"),
        "flare_energy_pct": a["energy_percentile"],
        "flare_novelty_p": a["novelty_p"],
        # the anomaly alarm: its p-value and the smallest false-alarm rate that flags the object
        "flare_anomaly_p": a.get("alarm_p"),
        "flare_alarm_far": a.get("alarm_far"),
        # false-alarm rate per unit time over the analyses of this source (flare.lifetime)
        "flare_lifetime_p": (a.get("lifetime") or {}).get("lifetime_p"),
        "flare_false_alarms_per_day": (a.get("lifetime") or {}).get("false_alarms_per_day"),
        # the same as the share of saved known sources at least as significant, and per week
        "flare_lifetime_fraction": (a.get("lifetime") or {}).get("lifetime_false_alarm_fraction"),
        "flare_false_alarms_per_week": (a.get("lifetime") or {}).get("false_alarms_per_week"),
        "flare_far_level": (a.get("lifetime") or {}).get("level"),
        # review priority from operator confirmations (flare.review): smaller p = review first
        "flare_review_p": (a.get("review") or {}).get("review_p"),
        "flare_consensus": a.get("consensus"),
        "flare_verdict": verdict.get("verdict"),
        "flare_priority": verdict.get("priority"),
    }
    if pe and pe.get("status") == "conditional":
        # SN Ia parameters (SALT3), each with the half-width of its 68% interval
        out["flare_pe_day"] = pe["model_horizon_days"]
        for name, key in (("t0_mjd", "t0_mjd"), ("mB", "mB"), ("x1", "x1"), ("c", "c")):
            par = pe["parameters"][key]
            out[f"flare_pe_{name}"] = round(par["value"], 4)
            out[f"flare_pe_{name}_err68"] = round((par["interval68"][1] - par["interval68"][0]) / 2, 4)
    if next_obs and next_obs.get("status") == "ok":
        out["flare_next_obs_day"] = next_obs["observation_cutoff_days"]
        out["flare_next_best_band"] = next_obs.get("best_band")
        for b_name in ("g", "r"):
            b_info = (next_obs.get("bands") or {}).get(b_name) or {}
            if b_info.get("status") == "ok":
                p_val = b_info.get("p_singleton_calibrated", b_info["p_singleton"])
                out[f"flare_next_p_singleton_{b_name}"] = round(float(p_val), 4)
                out[f"flare_next_delta_s_{b_name}"] = round(float(b_info["delta_S"]), 4)
    return {k: v for k, v in out.items() if v is not None and not (isinstance(v, float) and math.isnan(v))}


def skyportal_annotations(cls: dict, verdict: dict, pe: dict | None = None, next_obs: dict | None = None) -> list:
    """The webhook form: a list of {origin, data}; a flat dict is silently dropped by SkyPortal."""
    return [{"origin": SKYPORTAL_ORIGIN, "data": annotations_for(cls, verdict, pe, next_obs)}]


def skyportal_classifications(cls: dict) -> list:
    """One ml classification of the predicted class on the Sitewide Taxonomy."""
    label = FLARE_TO_TAXONOMY.get(cls.get("predicted"))
    if not label:
        return []
    prob = cls.get("probabilities_coarse", {}).get(cls["predicted"], cls["probabilities"].get(cls["predicted"]))
    return [{"taxonomy": SKYPORTAL_TAXONOMY, "classification": label,
             "probability": prob, "ml": True, "origin": SKYPORTAL_ORIGIN}]




FORECAST_HORIZONS = (5, 10, 15, 20, 30)
SKYPORTAL_FILTER = {"g": "ztfg", "r": "ztfr"}


def forecast_overlay(rows, context: dict, z, params: dict) -> dict:
    """Forecast of the future g and r light curve from the FLARE analysis engine, shaped as
    SkyPortal's ``model_lightcurve`` overlay: {filter: [[mjd, mag, lower68, upper68], ...]}.

    The forecast day is the smallest shipped horizon (5, 10, 15, 20 or 30 d) that contains every
    detection so far, capped at 30 d (later detections are then not used); the blend recipe is used
    at 10 and 20 d. No forecast is returned once the detections span more than 90 d."""
    from .fetch import to_events
    from .analysis import FlareAnalysis
    rows = sorted(rows)
    first, last = float(rows[0][0]), float(rows[-1][0]); age = last - first
    if age > 90:
        return dict(status="skipped", reason="detections span more than 90 d")
    n_g = sum(1 for r in rows if int(r[1]) == 1); n_r = sum(1 for r in rows if int(r[1]) == 2)
    if len(rows) < 8 or n_g < 2 or n_r < 2:      # the same minimum as the classifier's insufficient_data rule
        return dict(status="skipped", reason=f"too few detections for a forecast ({len(rows)} total, {n_g} g, {n_r} r; need 8, with 2 in g and r)")
    h = int(params.get("forecast_horizon") or next((H for H in FORECAST_HORIZONS if H >= age), FORECAST_HORIZONS[-1]))
    recipe = "blend" if h in (10, 20) else "grid"
    events = to_events(list(rows), horizon_days=100.0)
    ctx = {k: v for k, v in (context or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
    if z is not None:
        ctx["z_phot"] = float(z)
    out = FlareAnalysis().forecast(events, h, context=ctx, recipe=recipe)
    curves = {}
    for band, name in SKYPORTAL_FILTER.items():
        b = (out.get("bands") or {}).get(band) or {}
        if b.get("status", "ok") != "ok" or "magnitude" not in b:
            continue
        days, mag = b["days"], b["magnitude"]; lo, hi = b.get("lower68", mag), b.get("upper68", mag)
        curves[name] = [[round(first + float(d), 5), round(float(m), 4), round(float(l), 4), round(float(u), 4)]
                        for d, m, l, u in zip(days, mag, lo, hi) if m is not None and math.isfinite(float(m))]
    return dict(status="ok" if curves else "insufficient_data", forecast_horizon_days=h, recipe=recipe,
                routing_class=out.get("routing_class"), band_calibration=out.get("band_calibration"),
                model_lightcurve=curves, detections_used_until_day=min(age, h),
                note="68% band; the first point of each curve is the last detection on the forecast day")


PE_HORIZONS = (5, 10, 20)
NEXT_OBS_HORIZONS = (5, 10)


def next_obs_block(rows, context: dict, z, params: dict) -> dict:
    """Calibrated next-night set-closure probabilities and expected narrowing at day 5 or 10."""
    from .fetch import to_events
    from .analysis import FlareAnalysis
    rows = sorted(rows)
    first, last = float(rows[0][0]), float(rows[-1][0]); age = last - first
    if params.get("next_obs_horizon") is None and age > NEXT_OBS_HORIZONS[-1]:
        return dict(status="skipped", reason=f"detections span {age:.1f} d (> {NEXT_OBS_HORIZONS[-1]} d)")
    raw_mode = params.get("next_obs")
    recipe = str(raw_mode).lower() if str(raw_mode).lower() in ("grid", "gamut") else "gamut"
    n_g = sum(1 for r in rows if int(r[1]) == 1); n_r = sum(1 for r in rows if int(r[1]) == 2)
    if len(rows) < 8 or (recipe == "grid" and (n_g < 2 or n_r < 2)):
        return dict(status="skipped", reason=f"too few detections for next-observation value ({len(rows)} total, {n_g} g, {n_r} r)")
    h = int(params.get("next_obs_horizon") or next((H for H in NEXT_OBS_HORIZONS if H >= age), NEXT_OBS_HORIZONS[-1]))
    events = to_events(list(rows), horizon_days=100.0)
    ctx = {k: v for k, v in (context or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
    if z is not None:
        ctx["z_phot"] = float(z)
    return FlareAnalysis().next_observation_value(events, h, context=ctx, recipe=recipe)


def pe_block(rows, context: dict, z, params: dict) -> dict:
    """SALT3 parameters (t0, mB, x1, c) of a photometric SN Ia from the FLARE analysis engine, with
    conformal 68% and 95% intervals.

    The estimation day is the smallest shipped horizon (5, 10 or 20 d) that contains every detection
    so far, capped at 20 d (later detections are then not used). The estimate is conditional on the
    Ia class, so it is returned only when the 90% conformal set of the classifier at the estimation
    day is exactly {SN_Ia}, the gate of ``FlareAnalysis.analyze``; ``pe="force"`` skips the gate for
    a source already confirmed as SN Ia. ``t0`` is also given as an MJD."""
    from .fetch import to_events
    from .analysis import FlareAnalysis, feature_frame as analysis_frame, observed_events
    rows = sorted(rows)
    first, last = float(rows[0][0]), float(rows[-1][0]); age = last - first
    n_g = sum(1 for r in rows if int(r[1]) == 1); n_r = sum(1 for r in rows if int(r[1]) == 2)
    if len(rows) < 8 or n_g < 2 or n_r < 2:      # the same minimum as the forecast
        return dict(status="skipped", reason=f"too few detections for parameter estimation ({len(rows)} total, {n_g} g, {n_r} r; need 8, with 2 in g and r)")
    h = int(params.get("pe_horizon") or next((H for H in PE_HORIZONS if H >= age), PE_HORIZONS[-1]))
    events = to_events(list(rows), horizon_days=100.0)
    ctx = {k: v for k, v in (context or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
    if z is not None:
        ctx["z_phot"] = float(z)
    engine = FlareAnalysis()
    engine._metadata("pe_ia", h)
    forced = str(params.get("pe")).lower() == "force"
    if not forced:
        gx, _ = analysis_frame(observed_events(events, h), ctx)
        clf = engine._classifier_at(h)
        gate = clf.conformal_report(gx.reindex(columns=clf.feature_names))[0]
        if gate["set"] != ["SN_Ia"]:
            return dict(status="abstained", model_horizon_days=h, gate_set=gate["set"],
                        reason=f"SN Ia is not the only class in the 90% set at day {h}")
    out = engine.pe(events, h, context=ctx)
    t0 = out["parameters"]["t0"]
    out["parameters"]["t0_mjd"] = dict(value=round(first + t0["value"], 4),
                                       interval68=[round(first + v, 4) for v in t0["interval68"]],
                                       interval95=[round(first + v, 4) for v in t0["interval95"]])
    out["units"]["t0_mjd"] = "MJD of the SALT3 t0 (B-band maximum)"
    out.update(gate="forced by the caller (pe='force')" if forced else f"90% set is {{SN_Ia}} at day {h}",
               detections_used_until_day=round(min(age, h), 2))
    return out


def pe_summary(pe: dict) -> str:
    """One clause for the status message."""
    par = pe["parameters"]
    half = lambda k: (par[k]["interval68"][1] - par[k]["interval68"][0]) / 2  # noqa: E731
    return (f"SN Ia fit from the day-{pe['model_horizon_days']} model (68%): "
            f"t0 MJD {par['t0_mjd']['value']:.1f} +/- {half('t0_mjd'):.1f}, mB {par['mB']['value']:.2f} +/- {half('mB'):.2f}, "
            f"x1 {par['x1']['value']:.2f} +/- {half('x1'):.2f}, c {par['c']['value']:.2f} +/- {half('c'):.2f}")


def reconstruction_overlay(rows) -> dict:
    """FLARE's Matern-3/2 GP reconstruction of the observed g and r light curve, in the same
    ``model_lightcurve`` form as the forecast, so SkyPortal draws the model over the data."""
    from .fetch import to_events
    from .analysis import reconstruct
    rows = sorted(rows)
    first = float(rows[0][0])
    out = reconstruct(to_events(list(rows), horizon_days=100.0))
    curves = {}
    for band, name in SKYPORTAL_FILTER.items():
        b = (out.get("bands") or {}).get(band) or {}
        if b.get("status") != "ok":
            continue
        curves[name] = [[round(first + float(d), 5), round(float(m), 4), round(float(l), 4), round(float(u), 4)]
                        for d, m, l, u in zip(b["days"], b["magnitude"], b["lower68"], b["upper68"])
                        if m is not None and math.isfinite(float(m))]
    curves = {k: v for k, v in curves.items() if v}
    return dict(status="ok" if curves else "insufficient_data", method=out.get("method"),
                calibration=out.get("calibration"), model_lightcurve=curves,
                note="68% band from the GP standard deviation and the pooled empirical factor")


def join_overlays(reconstruction: dict | None, forecast: dict | None) -> dict:
    """One curve per filter: the reconstruction over the observed span, then the forecast points
    after its end (forecast points inside the observed span would double back in time)."""
    rec = (reconstruction or {}).get("model_lightcurve") or {}
    fc = (forecast or {}).get("model_lightcurve") or {}
    joined = {}
    for name in sorted(set(rec) | set(fc)):
        head = rec.get(name, [])
        end = head[-1][0] if head else -math.inf
        joined[name] = head + [p for p in fc.get(name, []) if p[0] > end]
    return {k: v for k, v in joined.items() if v}


def alert_block(resource_id: str, params: dict) -> dict:
    """Eight-class answer of the alert-level classifier (flare.alerts) at the latest alert of the object.

    ``alert_data`` in the parameters is the record BOOM keeps for the object (candidate,
    prv_candidates, cross_matches); when it is absent the record is fetched from BOOM."""
    from . import alerts as AL
    rec = params.get("alert_data") or AL.fetch_boom(resource_id)
    out = AL.load().predict(rec["candidate"], rec.get("prv_candidates"), rec.get("cross_matches"))
    out.update(status="ok", candid=rec.get("candid") or rec["candidate"].get("candid"), jd=float(rec["candidate"]["jd"]),
               proba={k: round(v, 4) for k, v in out["proba"].items()}, probability=round(out["probability"], 4))
    return out


def rare_block(resource_id: str, params: dict) -> dict:
    """Score of flare.rare for classes outside the six, from the BOOM record of the object (``alert_data`` in the
    parameters when the bridge stages it, otherwise fetched from BOOM)."""
    from . import alerts as AL, rare as RR
    rec = params.get("alert_data") or AL.fetch_boom(resource_id)
    return RR.load().score_record(rec)


def rare_summary(r: dict) -> str:
    """One clause for the status message."""
    m = r.get("M_peak_nearest_galaxy")
    return (f"rare-class score {r['score']:.2f} ({r['known_fraction_above']:.1%} of known objects score as high"
            + (f", M_peak {m:.1f} at the nearest NED galaxy" if m is not None else "") + ")")


def alert_summary(alert: dict) -> str:
    """One clause for the status message."""
    return (f"alert classifier ({alert['n_detections']} alerts): {alert['label']} (p={alert['probability']:.2f}), "
            f"90% set {{{'|'.join(alert['prediction_set'])}}}")


def per_analysis_rows(life_ref, p_by_k: dict, history: dict) -> list[dict]:
    """The replayed analyses of one light curve, for a view of the run as the detections arrived: at
    each detection count, the p-value of that analysis alone, the lifetime false-alarm fraction of the
    analyses up to it (the share of known objects at least as significant over their life) and the
    class probabilities."""
    out = []
    for k in sorted(p_by_k):
        sig = life_ref.significance({j: p for j, p in p_by_k.items() if j <= k})
        span_k, probs = history.get(k, (None, None))
        out.append({"n_detections": int(k), "span_days": round(span_k, 2) if span_k is not None else None,
                    "alarm_p": round(float(p_by_k[k]), 4),
                    "false_alarm_fraction": sig["lifetime_false_alarm_fraction"],
                    "probabilities": probs})
    return out


def analyze(rows, redshift, params: dict | None, resource_id: str = "obj", work_dir: str = ".") -> dict:
    """rows: sorted (mjd, fid, mag, magerr) detections; redshift: SkyPortal value or None."""
    from .fetch import to_events

    params = {**DEFAULTS, **(params or {})}
    horizon = float(params["horizon_days"])
    from .fetch import detections
    n_input = len(list(rows))
    rows = sorted(detections(list(rows), params.get("min_snr")))
    events = to_events(list(rows), horizon_days=horizon)
    if events is None or len(events) < 2:
        raise ValueError("too few detections inside the horizon")
    z = _to_float(params.get("redshift"))
    if z is None:
        z = redshift
    context: dict = {}
    if str(params["context"]).lower() != "none":
        c = resolve_coords(params, resource_id)
        if c:
            try:
                from .context import context_features
                # Pre-staged cross-matches (e.g. from BOOM) -> run the context block
                # fully offline, no MAST/Data Lab calls; absent -> live (unchanged).
                provided = params.get("context_data")
                context = context_features(c[0], c[1], peak_mag=None, provided=provided)
            except Exception as e:  # noqa: BLE001 — context is optional by design; the model tolerates NaN
                context = {"_error": f"{type(e).__name__}: {e}"}
    X, peak, ctx = feature_frame(events, context, z)
    span = float(events[:, 0].max() - events[:, 0].min()) if len(events) else 0.0
    h_model = phase_horizon(span) if _as_bool(params.get("phase_models"), True) else None
    cls = classify(X, float(params["base_rate"]), horizon=h_model)
    # false-alarm rate per unit time: the prefixes of the light curve are replayed with the schedule of the
    # shipped reference (flare.lifetime), so the service needs no memory of its earlier analyses
    from . import lifetime as LT
    from .config import BTS6
    life_ref = LT.load(Path(BTS6.model_paths["top"]).parent) if _as_bool(params.get("lifetime"), True) else None
    history = {}     # class probabilities of the earlier analyses, for the card
    per_analysis = None
    if life_ref is not None:
        p_by_k = {}
        for k in LT.steps(len(rows)):
            if k == len(rows):
                p_by_k[k] = float(cls["anomaly"]["alarm_p"]); continue
            ev_k = to_events(list(rows[:k]), horizon_days=horizon)
            if ev_k is None or len(ev_k) < MIN_DETECTIONS:
                continue
            try:
                X_k, _, _ = feature_frame(ev_k, context, z)
                span_k = float(ev_k[:, 0].max() - ev_k[:, 0].min())
                h_k = phase_horizon(span_k) if _as_bool(params.get("phase_models"), True) else None
                cls_k = classify(X_k, float(params["base_rate"]), horizon=h_k)
                p_by_k[k] = float(cls_k["anomaly"]["alarm_p"]); history[k] = (span_k, cls_k["probabilities"])
            except Exception:  # noqa: BLE001 - a prefix that cannot be featurised is skipped, as the service would
                continue
        if p_by_k:
            cls["anomaly"]["lifetime"] = {**life_ref.significance(p_by_k), "stream_rate_per_day": life_ref.rate_per_day,
                                          "n_reference": int(len(life_ref.p_life_ref)),
                                          "alarm_level": LIFETIME_ALARM_LEVEL}
            history[len(rows)] = (span, cls["probabilities"])
            per_analysis = per_analysis_rows(life_ref, p_by_k, history)
    bands = events[:, 2].astype(int) if len(events) else []
    n_g, n_r = int((bands == 0).sum()), int((bands == 1).sum())
    verdict = rule_verdict(cls, ctx, int(len(events)), n_g, n_r)
    # A specific class is posted only when the 90% set is exactly that class, whatever the verdict:
    # under anomaly_review the argmax is often excluded by its own set (the conformal echo of the anomaly
    # score), and under likely_stellar_or_agn the set may still be open. Too few points or a label that
    # contradicts the host post nothing; otherwise a set that is all supernova types posts the coarse
    # "SN" (taxonomy "Supernova") unless coarse_labels is off. The probabilities and the set stay in the
    # JSON and the annotation; predicted = None means the bridge posts no ML Classification.
    singleton_ok = len(cls["prediction_set"]) == 1 and cls["predicted"] in cls["prediction_set"]
    withheld = verdict["verdict"] in ("insufficient_data", "host_mismatch") or not singleton_ok
    if withheld:
        coarse = (coarse_label(cls) if verdict["verdict"] not in ("insufficient_data", "host_mismatch")
                  and _as_bool(params.get("coarse_labels"), True) else None)
        cls = {**cls, "predicted_if_forced": cls["predicted"], "predicted": coarse}
        if coarse:
            cls["probabilities_coarse"] = {"SN": round(sum(cls["probabilities"][c] for c in SN_CLASSES), 4)}
    if _as_bool(params.get("agent")):
        rep = agent_verdict(resource_id, events, ctx, X, peak, horizon)
        if rep:
            verdict = {k: rep[k] for k in ("verdict", "priority", "summary", "evidence", "suggested_action", "caveats")}
            verdict["source"] = "agent"
    work = Path(work_dir).resolve(); work.mkdir(parents=True, exist_ok=True)
    a = cls["anomaly"]
    setstr = "{" + "|".join(cls["prediction_set"]) + "}"
    far = a.get("alarm_far")
    flagged = f"flagged at {100 * far:g}% FAR" if far else "not flagged at 10% FAR"
    anom = (f"anomaly {a.get('alarm_score', 'energy')} p={a.get('alarm_p', a['novelty_p']):.3f}, {flagged} "
            f"({a.get('calibration', 'full')} calibration)" if a.get("calibrated", True)
            else f"anomaly score not calibrated at this phase (energy percentile {a['energy_percentile']:.1f} for the record)")
    life = a.get("lifetime")
    if life is not None:
        frac = life.get("lifetime_false_alarm_fraction")
        if frac is not None and life.get("false_alarms_per_week") is not None:
            one_in = life.get("one_in_alerts")
            anom += (f"; over {life['n_analyses']} analyses, {100 * frac:.1f}% of saved known sources are as significant, "
                     f"i.e. {life['false_alarms_per_week']:g} false alarms per week ({life['rate_in_words']}"
                     + (f", 1 in {one_in / 1e6:g} million alerts" if one_in else "") + ")"
                     + ("; anomaly alarm (one false alarm a week or rarer)" if life["levels"].get(LIFETIME_ALARM_LEVEL) else ""))
        else:
            anom += f"; over {life['n_analyses']} analyses no false-alarm level reached"
    head = f"FLARE ({cls['model']}, {len(events)} detections over {span:.1f} d)"
    if verdict["verdict"] == "ambiguous" and cls["predicted"] == "SN":
        message = (f"{head}: supernova (p={cls['probabilities_coarse']['SN']:.2f}), type unresolved, 90% set {setstr}, "
                   f"most probable {cls['predicted_if_forced']} (p={max(cls['probabilities'].values()):.2f}); {anom}")
    elif verdict["verdict"] == "ambiguous":
        message = (f"{head}: 90% set {setstr}, most probable {cls['predicted_if_forced']} "
                   f"(p={max(cls['probabilities'].values()):.2f}); no single class yet; {anom}")
    elif verdict["verdict"] == "host_mismatch":
        message = (f"FLARE: fast transient, class unresolved; the light curve looks CV-like "
                   f"(p={max(cls['probabilities'].values()):.2f}) but sits {ctx['host_sep']:.1f}\" from an extended source "
                   f"(PSF-Kron {ctx['host_ext']:.2f}) with no point source underneath, so no class is reported; "
                   f"credibility {cls['credibility']:.2f}, {anom}; "
                   f"triage host_mismatch (priority {verdict['priority']}): spectrum recommended")
    elif cls["predicted"] is None and verdict["verdict"] not in ("insufficient_data",):
        message = (f"{head}: 90% set {setstr} does not single out the most probable class "
                   f"{cls['predicted_if_forced']} (p={max(cls['probabilities'].values()):.2f}); no class reported; "
                   f"{anom}; triage {verdict['verdict']} (priority {verdict['priority']})")
    elif cls["predicted"] is None:
        message = (f"{head}: insufficient data (need {MIN_DETECTIONS}); no class reported "
                   f"(the most probable would be {cls['predicted_if_forced']}, p={max(cls['probabilities'].values()):.2f}); {anom}")
    else:
        message = (f"{head}: {cls['predicted']} (p={max(cls['probabilities'].values()):.2f}), 90% set {setstr}, "
                   f"credibility {cls['credibility']:.2f}, {anom}; triage {verdict['verdict']} (priority {verdict['priority']})")
    forecast = None
    if verdict["verdict"] == "host_mismatch":
        forecast = dict(status="skipped", reason="no headline class: the forecast models are trained on the six classes")
    elif _as_bool(params.get("forecast"), True):
        try:
            forecast = forecast_overlay(rows, ctx, z, params)
        except Exception as e:  # noqa: BLE001 — the forecast is optional; classification and anomaly stand on their own
            forecast = dict(status="error", reason=f"{type(e).__name__}: {e}")
    pe = None
    if verdict["verdict"] == "host_mismatch":
        pe = dict(status="skipped", reason="no headline class: the estimate is conditional on SN Ia")
    elif _as_bool(params.get("pe"), True) or str(params.get("pe")).lower() == "force":
        try:
            pe = pe_block(rows, ctx, z, params)
        except Exception as e:  # noqa: BLE001 — optional, as the forecast
            pe = dict(status="error", reason=f"{type(e).__name__}: {e}")
    if pe and pe.get("status") == "conditional":
        message += "; " + pe_summary(pe)
    alert = None
    if _as_bool(params.get("alerts"), False):
        try:
            alert = alert_block(resource_id, params)
        except Exception as e:  # noqa: BLE001 - optional, as the forecast
            alert = dict(status="error", reason=f"{type(e).__name__}: {e}")
    if alert and alert.get("status") == "ok":
        message += "; " + alert_summary(alert)
    rare_out = None
    if _as_bool(params.get("rare"), False):
        try:
            rare_out = rare_block(resource_id, params)
        except Exception as e:  # noqa: BLE001 - optional, as the forecast
            rare_out = dict(status="error", reason=f"{type(e).__name__}: {e}")
    if rare_out and rare_out.get("status") == "ok":
        message += "; " + rare_summary(rare_out)
    next_obs = None
    next_obs_param = params.get("next_obs")
    if _as_bool(next_obs_param) or str(next_obs_param).lower() in ("grid", "gamut"):
        if verdict["verdict"] == "host_mismatch":
            next_obs = dict(status="skipped", reason="no headline class: next-observation models assume the six BTS classes")
        else:
            try:
                next_obs = next_obs_block(rows, ctx, z, params)
            except Exception as e:  # noqa: BLE001 — optional diagnostic block
                next_obs = dict(status="error", reason=f"{type(e).__name__}: {e}")
    result = {
        "status": "success", "message": message,
        "results": {"resource_id": resource_id, "n_detections": int(len(events)), "n_rows_input": int(n_input),
                    "detection_floor": f"SNR >= {params.get('min_snr')} (magerr <= {1.0857 / float(params['min_snr']):.3f})" if params.get("min_snr") else None,
                    "horizon_days": horizon, "span_days": round(span, 2), "model": cls["model"],
                    "peak_mag_observed": round(peak, 3), "redshift_used": z if z is not None else ctx.get("z_phot"),
                    "redshift_source": "skyportal" if z is not None else ("host photo-z" if ctx.get("z_phot") else None),
                    "classification": cls, "context": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ctx.items()},
                    "context_error": context.get("_error"), "triage": verdict,
                    **({"per_analysis": per_analysis} if per_analysis else {})},
        "annotations": skyportal_annotations(cls, verdict, pe, next_obs), "classifications": skyportal_classifications(cls),
        "annotations_flat": annotations_for(cls, verdict, pe, next_obs), "plot_files": [],
    }
    reconstruction = None
    if _as_bool(params.get("reconstruction"), True):
        try:
            reconstruction = reconstruction_overlay(rows)
        except Exception as e:  # noqa: BLE001 — the overlay is optional, as the forecast
            reconstruction = dict(status="error", reason=f"{type(e).__name__}: {e}")
    if alert and alert.get("status") == "ok":
        extra = {"flare_alert_class": alert["label"], "flare_alert_p": alert["probability"],
                 "flare_alert_set": "|".join(alert["prediction_set"])}
        result["annotations_flat"].update(extra)
        for row in result["annotations"]:
            row["data"].update(extra)
    if rare_out and rare_out.get("status") == "ok":
        extra = {"flare_rare_score": rare_out["score"], "flare_rare_known_fraction_above": rare_out["known_fraction_above"]}
        result["annotations_flat"].update(extra)
        for row in result["annotations"]:
            row["data"].update(extra)
    for key, block in (("forecast", forecast), ("reconstruction", reconstruction), ("pe", pe), ("alerts", alert), ("rare", rare_out), ("next_observation", next_obs)):
        if block is not None:
            result["results"][key] = {k: v for k, v in block.items() if k != "model_lightcurve"}
    if _as_bool(params.get("plot"), True):
        try:      # the card; the plain light curve if it cannot be drawn
            from .card import make_card
            result["plot_files"] = [make_card(result, rows, work / f"{resource_id}_flare.png", title=str(resource_id), history=history,
                                              forecast_curves=(forecast or {}).get("model_lightcurve"))]
        except Exception:  # noqa: BLE001 - the plot is optional
            result["plot_files"] = plot_lightcurve(events, cls, resource_id, work)
    overlay = join_overlays(reconstruction, forecast)
    if overlay:
        result["model_lightcurve"] = overlay
    try:      # what SkyPortal draws for this run; without it SkyPortal builds a default card
        from .summary_card import summary_card
        result["summary_card"] = summary_card(result)
    except Exception:  # noqa: BLE001 - the card is optional
        pass
    return result
