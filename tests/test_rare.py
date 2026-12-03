"""flare.rare: features from a BOOM record and the scoring interface, on a synthetic record and a tiny model."""
import json
import numpy as np
import pytest

from flare import rare

lgb = pytest.importorskip("lightgbm")


def record(n=12, peak=18.0, dist=0.8, sep=600.0, jd0=2460000.5, fade=0.2):
    det = []
    for i in range(n):
        t = jd0 + i * 1.0
        for band, off in (("g", 0.0), ("r", 0.02)):
            det.append(dict(jd=t + off, band=band, magpsf=peak + fade * i + (0.1 if band == "g" else 0.0), sigmapsf=0.05,
                            isdiffpos=True, drb=0.99, rb=0.9, fwhm=2.0, elong=1.1))
    det.append(dict(jd=jd0 + 3.3, band="r", magpsf=19.0, sigmapsf=0.05, isdiffpos=False, drb=0.9))      # negative: ignored
    det.append(dict(jd=jd0 + 4.3, band="r", magpsf=19.0, sigmapsf=0.9, isdiffpos=True, drb=0.9))        # too noisy: ignored
    return dict(candidate=dict(ra=10.68, dec=41.27, distnr=5.0, magnr=21.0, sharpnr=0.0, sgscore1=0.5, distpsnr1=4.0, ndethist=n, ncovhist=300),
                prv_candidates=det, prv_nondetections=[dict(jd=jd0 - 1.0, band="r", diffmaglim=20.5)],
                fp_hists=[dict(jd=jd0 - 40, band="r", psfFlux=5.0, psfFluxErr=10.0, magzpsci=26.0, diffmaglim=20.0)],
                properties=dict(star=False, stationary=True, near_brightstar=False, rock=False),
                cross_matches=dict(NED=[dict(DistMpc=dist, DistMpc_method="zIndependent", distance_arcsec=sep, Diam=11000.0, Mstar=1e11)],
                                   TNS=[dict(name="2024abc", type="SN Ia")], VSX=[dict(name="V1", types="N")],
                                   LSDR10=[dict(distance_arcsec=3.0, objtype="SER", flux_r=100.0, flux_g=60.0, flux_z=150.0, shape_r=2.0, z_phot_median=0.05, z_phot_std=0.01)]))


def test_reduce_drops_labels():
    red = rare.reduce_record(record())
    assert "TNS" not in red["xm"] and "VSX" not in red["xm"] and "NED" in red["xm"]


def test_detections_filter():
    rows = rare.detections(rare.reduce_record(record(n=5))["det"])
    assert rows.shape == (10, 4) and set(rows[:, 1]) == {1.0, 2.0} and rows[0, 0] < 60001


def test_features_distance_and_shape():
    f = rare.features(rare.reduce_record(record(peak=18.0, dist=0.8)))
    assert f["n_det"] == 24 and f["n_nights"] == 12 and f["peak_band"] == "r"
    assert f["ned_nearest_M_peak"] == pytest.approx(18.0 - 5 * np.log10(0.8) - 25, abs=0.11)
    assert f["ned_on_disc"] is True and f["ned_nearest_distance_is_redshift_independent"] is True
    assert f["t_half_days"] == pytest.approx(4.0, abs=0.2) and f["mean_decline_mag_per_day"] == pytest.approx(0.2, abs=0.01)
    assert f["last_nondet_days_before"] == pytest.approx(1.0, abs=0.05) and f["fp_n_3sigma_before"] == 0
    assert f["legacy_galaxy_type"] == "SER" and f["M_peak_at_photoz"] < -18 and 20 <= f["abs_galactic_latitude_deg"] <= 23
    assert "alert_n_negative" in f and f["alert_n_negative"] == 1


def test_no_detection():
    rec = record(n=0)
    rec["prv_candidates"] = []
    assert rare.features(rare.reduce_record(rec)) is None


def test_model_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    recs = [record(n=int(rng.integers(4, 15)), peak=float(rng.uniform(17, 19)), dist=0.8, fade=0.2) for _ in range(40)] + \
           [record(n=int(rng.integers(4, 15)), peak=float(rng.uniform(17, 19)), dist=float(rng.uniform(80, 300)), sep=5.0, fade=0.05) for _ in range(80)]
    y = np.array([1] * 40 + [0] * 80)
    feats = [rare.features(rare.reduce_record(r)) for r in recs]
    names = sorted({k for f in feats for k in f})
    cats = {k: {v: i for i, v in enumerate(sorted({f[k] for f in feats if k in f}))} for k in rare.CATEGORICAL if k in names}
    X = np.vstack([rare.vector(f, names, cats) for f in feats])
    for seed in range(2):
        m = lgb.LGBMClassifier(n_estimators=20, num_leaves=4, min_child_samples=2, verbose=-1, random_state=seed).fit(X, y)
        m.booster_.save_model(str(tmp_path / f"rare_model_{seed}.txt"))
    known = np.sort(m.predict_proba(X[y == 0])[:, 1])
    (tmp_path / "rare_meta.json").write_text(json.dumps(dict(features=names, categories=cats, known_scores=known.tolist(),
                                                             thresholds=dict(known_top_5pct=float(np.quantile(known, 0.95))))))
    model = rare.load(tmp_path)
    near = model.score_record(record(n=8, peak=18.0, dist=0.8))
    far = model.score_record(record(n=8, peak=18.0, dist=150.0, sep=5.0, fade=0.05))
    assert near["status"] == "ok" and near["score"] > 0.8 > 0.2 > far["score"]
    assert near["known_fraction_above"] < 0.1 < far["known_fraction_above"] and near["flags"]["known_top_5pct"]
    assert near["drivers"] and near["M_peak_nearest_galaxy"] < -5 and len(near["drivers"]) == 5


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        rare.load(tmp_path)
