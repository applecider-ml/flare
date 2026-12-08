"""Command line: classify objects and write the report.

    flare predict ZTF19acbzgog ZTF22abkfhua           # JSON to stdout
    flare report  ZTF19acbzgog ZTF22abkfhua -o r.html # the console page
    flare alerts  ZTF19acbzgog                        # alert-level classifier (BOOM record)
    flare rare    ZTF19acbzgog                        # score for classes outside the six (BOOM record)

Photometry comes from BOOM when BOOM_URL and credentials are set, otherwise
from ALeRCE; the host, photo-z, Gaia/WISE and pre-outburst blocks are queried
per position. Anything unavailable is left missing, which the models are
trained to tolerate.
"""
import argparse
import json
import sys

from . import __version__


def main(argv=None):
    ap = argparse.ArgumentParser(prog="flare", description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze", help="offline BTS6 analysis of local FLARE event files")
    p.add_argument("files", nargs="+")
    p.add_argument("--horizon", type=float, default=100.)
    p.add_argument("--forecast-horizon", type=int, choices=[5, 10, 15, 20, 30])
    p.add_argument("--forecast-recipe", choices=["grid", "blend", "gamut"], default="grid",
                   help="blend: day 10/20 blend; gamut: class-conditional level-set bands")
    p.add_argument("--gamut-mode", choices=["crossfit", "split"], default="crossfit",
                   help="calibration mode when --forecast-recipe gamut is selected")
    p.add_argument("--pe-horizon", type=int, choices=[5, 10, 20])
    p.add_argument("--next-obs-horizon", type=int, choices=[5, 10],
                   help="expected narrowing of the prediction set from one more g or r point tomorrow")
    p.add_argument("--context", help="JSON mapping file stem to external context, optionally z_phot")
    p.add_argument("--no-reconstruction", action="store_true")
    p.add_argument("--base-rate", type=float)
    p.add_argument("--html", action="store_true", help="write a self-contained analysis report")
    p.add_argument("-o", "--out")
    for name, help_ in [("predict", "class, prediction set and anomaly probability as JSON"),
                        ("report", "the same as a self-contained HTML console")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("ids", nargs="+", help="ZTF object identifiers")
        p.add_argument("-o", "--out", default=None,
                       help="output file (default: stdout for predict, "
                            "flare_report.html for report)")
        p.add_argument("--scheme", default="bts6", help="bts6 (default); broad5 needs weights trained with scripts/train.py")
        p.add_argument("--horizon", type=float, default=100.0,
                       help="days from first detection to use (default 100)")
    p = sub.add_parser("rare", help="score for transients outside the six classes, from the BOOM record")
    p.add_argument("ids", nargs="+", help="ZTF object identifiers")
    p.add_argument("--models", help="folder of the rare-class model (default: $FLARE_RARE_DIR or models/rare)")
    p.add_argument("-o", "--out", default=None)
    p = sub.add_parser("alerts", help="alert-level classifier (eight classes) at the latest alert, from BOOM")
    p.add_argument("ids", nargs="+", help="ZTF object identifiers")
    p.add_argument("--models", help="folder of the alert bundle (default: $FLARE_ALERTS_DIR or models/alerts8)")
    p.add_argument("-o", "--out", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "rare":
        from . import rare as RR
        model = RR.load(a.models)
        results = {}
        for oid in a.ids:
            try:
                results[oid] = r = RR.score_boom(oid, model)
                if r.get("status") == "ok":
                    print(f"  {oid}: rare score {r['score']:.3f}  ({r['known_fraction_above']:.1%} of known objects score as high)  "
                          f"M_peak at nearest galaxy {r['M_peak_nearest_galaxy']}", file=sys.stderr)
                else:
                    print(f"  {oid}: {r.get('status')}", file=sys.stderr)
            except Exception as e:  # noqa: BLE001 - one failed object does not stop the others
                results[oid] = {"error": f"{type(e).__name__}: {e}"}
                print(f"  {oid}: FAILED - {e}", file=sys.stderr)
        text = json.dumps(results, indent=1)
        if a.out:
            Path(a.out).write_text(text + "\n")
        else:
            print(text)
        return 0

    if a.cmd == "alerts":
        from . import alerts as AL
        clf = AL.load(a.models)
        results = {}
        for oid in a.ids:
            try:
                results[oid] = AL.classify_boom(oid, clf)
                r = results[oid]
                print(f"  {oid}: {r['label']} (p={r['probability']:.2f})  set={{{', '.join(r['prediction_set'])}}}  "
                      f"{r['n_detections']} alerts", file=sys.stderr)
            except Exception as e:  # noqa: BLE001 - one failed object does not stop the others
                results[oid] = {"error": f"{type(e).__name__}: {e}"}
                print(f"  {oid}: FAILED - {e}", file=sys.stderr)
        text = json.dumps(results, indent=1)
        if a.out:
            open(a.out, "w").write(text)
        else:
            print(text)
        return 0

    if a.cmd == "analyze":
        if a.forecast_recipe == "blend" and a.forecast_horizon not in (10, 20):
            ap.error("--forecast-recipe blend requires --forecast-horizon 10 or 20")
        if a.forecast_recipe == "gamut" and a.forecast_horizon is None:
            ap.error("--forecast-recipe gamut requires --forecast-horizon")
        from pathlib import Path
        from . import load_analysis
        from .data import load_events
        engine = load_analysis()
        contexts = json.loads(Path(a.context).read_text()) if a.context else {}
        results = {}
        for fp in a.files:
            # Full path keys preserve multiple files with the same basename.
            results[fp] = engine.analyze(load_events(fp), horizon_days=a.horizon,
                context=contexts.get(Path(fp).stem), forecast_horizon=a.forecast_horizon,
                pe_horizon=a.pe_horizon, include_reconstruction=not a.no_reconstruction,
                base_rate=a.base_rate, forecast_recipe=a.forecast_recipe,
                gamut_mode=a.gamut_mode, next_obs_horizon=a.next_obs_horizon)
        if a.html:
            from .analysis_report import render_analysis
            text = render_analysis(results)
        else:
            text = json.dumps(results, indent=2, allow_nan=False)
        if a.out:
            Path(a.out).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0

    from . import load_classifier
    from .report import build_record, render

    horizon_int = int(a.horizon) if a.horizon in (5, 10, 20) else None
    clf = load_classifier(a.scheme, horizon_days=horizon_int)

    records, failed = {}, {}
    for oid in a.ids:
        try:
            records[oid] = build_record(oid, clf=clf, horizon_days=a.horizon)
            print(f"  {oid}: {records[oid]['conformal']['predicted']}"
                  f"  set={{{', '.join(records[oid]['conformal']['set'])}}}"
                  f"  P(anomaly)={records[oid]['anom']['p']*100:.1f}%",
                  file=sys.stderr)
        except Exception as e:                       # noqa: BLE001
            failed[oid] = str(e)
            print(f"  {oid}: FAILED — {e}", file=sys.stderr)
    if not records:
        print("nothing to report", file=sys.stderr)
        return 1

    if a.cmd == "predict":
        payload = {o: {k: v for k, v in r.items() if k not in ("mag",)}
                   for o, r in records.items()}
        if failed:
            payload["_failed"] = failed
        text = json.dumps(payload, indent=1)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(text)
    else:
        out = a.out or "flare_report.html"
        with open(out, "w", encoding="utf-8") as f:
            f.write(render(records))
        print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
