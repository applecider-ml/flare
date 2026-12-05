"""The SkyPortal summary card of one FLARE analysis (the `summary_card` contract, version 1).

SkyPortal draws the card on the source page from this data, next to the cards of the other
services, and compares the classes of all services in one table. The anomaly reads as the
lifetime false-alarm fraction (flare.lifetime): the share of ordinary objects that reach this
significance at some point of their life, over all their analyses; 15% of the stream is one false
alarm a day.
"""

WATERMELON = "#e11d6a"  # the accent of luna.style, as in the FLARE and ASTRAnet figures
FAR_MARKS = (0.15, 0.10, 0.05, 0.01)


def _reached(value, marks=FAR_MARKS):
    return [m for m in marks if value is not None and value <= m]


def summary_card(result: dict) -> dict:
    """The card of one analysis, from the dict `flare.skyportal.analyze` returns."""
    res = result.get("results") or {}
    cls = res.get("classification") or {}
    probs = cls.get("probabilities") or {}
    anomaly = cls.get("anomaly") or {}
    context = res.get("context") or {}
    forecast = res.get("forecast") or {}
    triage = res.get("triage") or {}
    label = cls.get("predicted")
    taxonomy = [c.get("classification") for c in result.get("classifications") or []]

    parts = [res.get("model"), f"{res.get('n_detections')} detections"]
    if res.get("span_days") is not None:
        parts[-1] += f" over {res['span_days']:.1f} d"
    card = {
        "version": 1,
        "title": "FLARE",
        "subtitle": " · ".join(p for p in parts if p),
        "prediction": {
            "label": label,
            "probability": probs.get(label),
            "classification": taxonomy[0] if taxonomy else None,
            "set": cls.get("prediction_set") or [],
            "coverage": cls.get("nominal_coverage") or (1 - cls["alpha"] if "alpha" in cls else None),
        },
        "blocks": [],
    }
    blocks = card["blocks"]
    if probs:
        blocks.append({"type": "scores", "title": "Class probabilities", "scores": probs})

    # Without a lifetime reference the p-value of this analysis is all there is.
    life = anomaly.get("lifetime") or {}
    p_one = anomaly.get("alarm_p")
    per_day = life.get("false_alarms_per_day")
    far = life.get("lifetime_false_alarm_fraction") if per_day else p_one
    levels = [f"{int(100 * t)}%" for t in sorted(FAR_MARKS) if far is not None and far <= t][:1]
    flagged = bool(levels) if far is not None else bool(anomaly.get("above_1pct_far"))
    text = f"Anomaly @ FAR {far:.0%}" if far is not None else "Anomaly"
    text += f": {life.get('rate_in_words')}" if flagged and per_day else ("" if flagged else " (alarm at 15%)")
    hint = (f"this analysis alone: p = {p_one:.2f}; over {life.get('n_analyses')} analyses: {per_day:.1f} false alarms a day"
            if per_day and p_one is not None else None)
    flags = [{"label": text, "level": "warning" if flagged else "default", "hint": hint, "color": WATERMELON}]
    if triage.get("verdict"):
        flags.append({"label": f"Triage: {triage['verdict']}", "level": "info" if triage.get("priority") else "default"})
    if res.get("redshift_used") is not None:
        flags.append({"label": f"z = {res['redshift_used']} ({res.get('redshift_source')})", "level": "default"})
    blocks.append({"type": "flags", "items": flags})
    # One quantity on two scales: the share of ordinary objects and the rate per unit time.
    if far is not None:
        blocks.append({"type": "meter", "title": "Anomaly @ FAR", "value": max(far, 1e-4), "min": 1, "max": 0.001, "log": True,
                       "color": WATERMELON, "level": "warning" if flagged else "info",
                       "caption": f"{far:.0%} of ordinary objects, over all their analyses" if per_day else f"p = {far:.2f}, this analysis",
                       "marks": [{"value": m, "label": f"{int(100 * m)}%"} for m in FAR_MARKS]})
    if per_day:
        blocks.append({"type": "meter", "title": "Anomaly rate", "value": per_day * 365, "min": 2000, "max": 0.3, "log": True,
                       "color": WATERMELON, "level": "warning" if flagged else "info",
                       "caption": f"{life.get('rate_in_words')}, over {life.get('n_analyses')} analyses",
                       "marks": [{"value": 365, "label": "1/day"}, {"value": 52, "label": "1/week"},
                                 {"value": 12, "label": "1/month"}, {"value": 1, "label": "1/year"}]})
    if flagged:
        card["alert"] = {"text": f"anomaly: {life['rate_in_words']}" if per_day else f"anomaly @ FAR {levels[0]}",
                         "level": "warning", "color": WATERMELON}

    # The light curve with the forecast; SkyPortal draws the photometry under it in its filter colours.
    series = []
    for band, points in (result.get("model_lightcurve") or {}).items():
        rows = [p for p in points if len(p) >= 4]
        if rows:
            series.append({"name": band, "filter": band, "mode": "line", "x": [p[0] for p in rows], "y": [p[1] for p in rows],
                           "lower": [min(p[2], p[3]) for p in rows], "upper": [max(p[2], p[3]) for p in rows]})
    if series:
        curves = {"type": "curves", "title": "Light curve and forecast (68% band)", "overlay": "photometry", "x_label": "MJD",
                  "y_label": "magnitude (AB)", "y_reversed": True, "series": series}
        if forecast.get("note"):
            curves["note"] = forecast["note"]
        blocks.append(curves)

    # The replayed analyses of this run, one column per detection count.
    per = [e for e in res.get("per_analysis") or [] if e.get("probabilities")]
    if len(per) >= 2:
        cols = [str(e["n_detections"]) for e in per]
        names = sorted(per[-1]["probabilities"], key=lambda c: -per[-1]["probabilities"][c])
        blocks.append({"type": "heatmap", "title": "Class probability as the detections arrived", "rows": names, "columns": cols,
                       "values": [[e["probabilities"].get(c) for e in per] for c in names], "max": 1,
                       "x_label": "detections used", "show_values": len(cols) <= 12})
        rows = [("Lifetime", [e.get("false_alarm_fraction") for e in per]), ("Individual analysis", [e.get("alarm_p") for e in per])]
        blocks.append({"type": "heatmap", "title": "Anomaly @ FAR as the detections arrived", "rows": [r for r, _ in rows], "columns": cols,
                       "values": [[len(_reached(v)) / len(FAR_MARKS) for v in vals] for _, vals in rows],
                       "labels": [[f"{int(100 * _reached(v)[-1])}%" if _reached(v) else None for v in vals] for _, vals in rows],
                       "level": "warning", "color": WATERMELON, "max": 1, "x_label": "detections used", "show_values": True})

    table = [[name, f"{context[key]:.2f}"] for key, name in (("M_pseudo", "pseudo absolute magnitude"), ("host_sep", "host separation (arcsec)"),
                                                              ("host_r", "host r magnitude"), ("w1w2", "WISE W1-W2"))
             if isinstance(context.get(key), (int, float))]
    if table:
        blocks.append({"type": "table", "title": "Context", "columns": ["", "value"], "rows": table})
    if forecast.get("status") and forecast["status"] != "ok":
        blocks.append({"type": "text", "text": f"Forecast skipped: {forecast.get('reason')}", "level": "default"})
    return card
