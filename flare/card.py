"""One-page card of a FLARE analysis, as a PNG for the SkyPortal analysis page.

    from flare.card import make_card
    make_card(result, rows, "flare_ZTF26abcdefg.png", title="ZTF26abcdefg", history=history, forecast_curves=curves)

`result` is the dictionary returned by flare.skyportal.analyze, `rows` the (mjd, fid, mag, magerr)
detections it used, `history` the class probabilities of the earlier analyses of the same light
curve, {detection count: (span in days, {class: probability})}, and `forecast_curves` the forecast as
{filter: [[mjd, mag, lower68, upper68], ...]}. The page shows the light curve with
the forecast and its 68% band, the class probabilities, the class probabilities as the detections
arrived, the anomaly false-alarm rate against alarms of one per day, week, month and year, and the
rare-class score among known objects. The band colours are those of the SkyPortal photometry plot."""
from __future__ import annotations

import numpy as np

ACCENT, DEEP, PINK, PALE, INK, MUTED = "#e11d6a", "#9f1239", "#f472b6", "#fce7f0", "#1f2933", "#6b7280"
SHADES = ("#f9fafb", PALE, "#fbcfe1", PINK, ACCENT)
# skyportal.handlers.api.photometry.get_color for ztfg, ztfr and ztfi
BANDS = {1: ("g", "ztfg", "#008000"), 2: ("r", "ztfr", "#FF0000"), 3: ("i", "ztfi", "#FFA500")}
FAR_LEVELS = ((365.25, "1/day"), (365.25 / 7, "1/week"), (12.0, "1/month"), (1.0, "1/year"))
FAR_MIN = 0.3            # right edge of the false-alarm axis, per year
RARE_LEVELS = ((0.05, "5%", "known_top_5pct"), (0.02, "2%", "known_top_2pct"), (0.01, "1%", "known_top_1pct"))
RARE_MIN = 1e-3
MAX_HISTORY = 60


def _strip(ax, edges, names, value, floor=None):
    """A shaded strip on a reversed log axis with a marker at `value`; `floor` hatches what the
    reference cannot resolve."""
    shades = SHADES if len(edges) == len(SHADES) + 1 else SHADES[:2] + SHADES[3:]
    for a, b, c in zip(edges[:-1], edges[1:], shades):
        ax.axvspan(b, a, color=c, lw=0)
    for v, name, c in zip(edges[1:-1], names, shades[1:]):
        ax.text(v * 0.9, 0.93, name, ha="left", va="top", fontsize=7.5, color="white" if c == ACCENT else INK,
                transform=ax.get_xaxis_transform())
    if floor and floor > edges[-1]:
        ax.axvspan(floor, edges[-1], facecolor="none", hatch="////", edgecolor="#9ca3af", lw=0, zorder=3)
    ax.plot([min(max(value, edges[-1]), edges[0])], [0.42], marker="v", ms=11, color=INK, mec="white", mew=1.4,
            clip_on=False, zorder=5)
    ax.set_xscale("log"); ax.set_xlim(edges[0], edges[-1]); ax.set_ylim(0, 1); ax.set_yticks([])


def make_card(result: dict, rows, path, title: str = "", history: dict | None = None, forecast_curves: dict | None = None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    from matplotlib.colors import LinearSegmentedColormap

    res = result["results"]; cls = res["classification"]; a = cls.get("anomaly") or {}
    life = a.get("lifetime") or {}; rare = res.get("rare") or {}; fc = res.get("forecast") or {}; pe = res.get("pe") or {}
    curves = forecast_curves or {}
    probs = cls["probabilities"]; classes = sorted(probs, key=lambda c: -probs[c]); P = np.array([probs[c] for c in classes])
    names = [c.replace("_", " ") for c in classes]
    cmap = LinearSegmentedColormap.from_list("flare", ["#ffffff", PALE, PINK, ACCENT, DEEP])
    rc = {"font.size": 9, "axes.edgecolor": "#d1d5db", "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
          "axes.labelcolor": INK, "text.color": INK, "font.family": "DejaVu Sans"}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(11.5, 6.6), facecolor="white")
        gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0, 0.95], left=0.06, right=0.975,
                              top=0.83, bottom=0.1, hspace=0.75, wspace=0.2)

        # header
        fig.text(0.06, 0.945, f"FLARE  ·  {title}" if title else "FLARE", fontsize=15, fontweight="bold", color=DEEP, va="center")
        label = (cls.get("predicted") or f"no class ({cls.get('predicted_if_forced')})").replace("_", " ")
        sub = (f"{label}  {P[0]:.2f}   ·   90% set {{{', '.join(cls.get('prediction_set') or [])}}}   ·   ".replace("_", " ") +
               f"{res['n_detections']} detections over {res['span_days']:.1f} d   ·   {cls.get('model', '')}")
        fig.text(0.06, 0.905, sub, fontsize=10.5, color=INK, va="center")
        alarm = bool((life.get("levels") or {}).get(life.get("alarm_level")))
        if life.get("rate_in_words"):
            right = f"anomaly: {life['rate_in_words']}   ·   " + ("alarm" if alarm else "no alarm")
        else:
            right = "anomaly: " + (f"flagged at {100 * a['alarm_far']:g}%" if a.get("alarm_far") else "not flagged")
        fig.text(0.975, 0.905, right, fontsize=10.5, color=DEEP if alarm else INK, ha="right", va="center",
                 fontweight="bold" if alarm else "normal")

        # light curve and forecast
        ax = fig.add_subplot(gs[:, 0]); rows = sorted(rows); t0 = float(rows[0][0]); last = float(rows[-1][0]) - t0
        for fid, (band, name, colour) in BANDS.items():
            pts = np.array([(r[0] - t0, r[2], r[3]) for r in rows if int(r[1]) == fid], dtype=float)
            if len(pts):
                ax.errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt="o", ms=4.5, lw=0.9, color=colour, mec=colour,
                            mfc=colour + "55", label=band, zorder=4)
            c = np.array(curves.get(name) or [], dtype=float)
            if c.ndim == 2 and len(c):
                ax.fill_between(c[:, 0] - t0, c[:, 2], c[:, 3], color=colour, alpha=0.14, lw=0, zorder=2)
                ax.plot(c[:, 0] - t0, c[:, 1], color=colour, lw=1.3, ls="--", zorder=3)
        ax.invert_yaxis(); ax.set_xlabel("days from first detection"); ax.set_ylabel("magnitude (AB)")
        ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
        if curves:
            ax.axvline(last, color=MUTED, lw=0.8, ls=":", zorder=1)
            head = f"Light curve and forecast (day-{fc.get('forecast_horizon_days')} model, 68% band)"
        else:
            head = "Light curve" + (f" (no forecast: {fc['reason']})" if fc.get("reason") else "")
        ax.set_title(head, loc="left", fontsize=9.5, color=INK)
        par = pe.get("parameters") if pe.get("status") == "conditional" else None
        if par:
            half = lambda k: (par[k]["interval68"][1] - par[k]["interval68"][0]) / 2  # noqa: E731
            ax.text(0.015, 0.03, f"SALT3, if SN Ia (68%): t0 {par['t0_mjd']['value']:.1f} ± {half('t0_mjd'):.1f}   "
                    f"mB {par['mB']['value']:.2f} ± {half('mB'):.2f}   x1 {par['x1']['value']:.2f} ± {half('x1'):.2f}   "
                    f"c {par['c']['value']:.2f} ± {half('c'):.2f}", transform=ax.transAxes, fontsize=8, color=INK, va="bottom")
        for s in ("top", "right"): ax.spines[s].set_visible(False)

        # class probabilities
        ax = fig.add_subplot(gs[0, 1]); y = np.arange(len(classes))[::-1]; in_set = set(cls.get("prediction_set") or [])
        ax.barh(y, P, color=[ACCENT if c in in_set else PINK for c in classes], height=0.68)
        for yi, p in zip(y, P): ax.text(min(p + 0.015, 0.93), yi, f"{p:.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 1); ax.tick_params(length=0)
        ax.set_title("Class probability (dark: in the 90% set)", loc="left", fontsize=9.5, color=INK)
        for s in ("top", "right"): ax.spines[s].set_visible(False)

        # class probabilities as the detections arrived
        ax = fig.add_subplot(gs[1, 1]); hist = dict(history or {})
        hist[len(rows)] = (float(res["span_days"]), probs)
        ks = sorted(hist)[-MAX_HISTORY:]
        H = np.array([[hist[k][1].get(c, 0.0) for k in ks] for c in classes], dtype=float)
        ax.imshow(H, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ticks = sorted(set(np.linspace(0, len(ks) - 1, min(len(ks), 6)).round().astype(int)))
        ax.set_xticks(ticks); ax.set_xticklabels([str(ks[i]) for i in ticks])
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(names); ax.tick_params(length=0)
        ax.set_xlabel("detections used, one column per analysis", fontsize=8.5)
        ax.set_title("Class probability as the detections arrived", loc="left", fontsize=9.5, color=INK)

        # anomaly false-alarm rate and rare-class score
        ok_rare = rare.get("status") == "ok" and rare.get("known_fraction_above") is not None
        sub_gs = gs[2, 1].subgridspec(2 if ok_rare else 1, 1, hspace=1.5)
        ax = fig.add_subplot(sub_gs[0])
        if life.get("false_alarms_per_day") is not None:
            rate = float(life["stream_rate_per_day"]) * 365.25; far = float(life["false_alarms_per_day"]) * 365.25
            n_ref = life.get("n_reference"); hi = max(rate, 400.0)
            _strip(ax, [hi] + [v for v, _ in FAR_LEVELS] + [FAR_MIN], [n for _, n in FAR_LEVELS], far,
                   floor=rate / (n_ref + 1) if n_ref else None)
            ax.set_title(f"Anomaly: false alarms per year ({life['n_analyses']} analyses)", loc="left", fontsize=9.5, color=INK)
            if n_ref and rate / (n_ref + 1) > FAR_MIN:
                ax.text(0.008, 0.93, "hatched:\nnot resolvable", fontsize=6, color=MUTED, transform=ax.transAxes, va="top", linespacing=0.95)
        else:
            ax.axis("off"); ax.text(0.0, 0.5, "Anomaly: false-alarm rate per unit time not available", va="center", fontsize=9, color=MUTED)
        if ok_rare:
            ax = fig.add_subplot(sub_gs[1]); frac = float(rare["known_fraction_above"])
            _strip(ax, [1.0] + [v for v, _, _ in RARE_LEVELS] + [RARE_MIN], [n for _, n, _ in RARE_LEVELS], frac)
            m, d = rare.get("M_peak_nearest_galaxy"), rare.get("nearest_galaxy_mpc")
            ax.set_title(f"Rare class: {100 * frac:.1f}% of known objects score as high", loc="left", fontsize=9.5, color=INK)
            if m is not None and d is not None:
                ax.text(0.008, 0.93, f"M {m:.1f} at {d:.0f} Mpc", fontsize=6.5, color=MUTED, transform=ax.transAxes, va="top")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))

        fig.savefig(str(path), dpi=130); plt.close(fig)
    return str(path)
