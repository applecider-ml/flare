"""flare.alerts: the alert-level classifier. The shipped bundle is large, so the tests build a
small bundle with the same file layout and check the data path, the recipe and the adapters."""
import json
import math

import numpy as np
import pytest

from flare import alerts as A

CLASSES = ["NuclearAGN", "CVLike", "StellarVariable", "TDE", "SNIa", "SESN", "HydrogenRichCC", "SLSN"]


def _candidates(n=14, t0=2460500.5):
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        out.append(dict(candid=1000 + i, jd=t0 + 0.75 * i, fid=1 + i % 2, magpsf=19.0 - 0.8 * math.exp(-((i - 6) / 4) ** 2),
                        sigmapsf=0.05 + 0.01 * rng.random(), ra=150.0, dec=30.0, sgscore1=0.1, distpsnr1=1.2,
                        rb=0.9, classtar=0.95, ndethist=i + 1, ncovhist=40 + i, diffmaglim=20.5, fwhm=2.1))
    return out


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    lgb = pytest.importorskip("lightgbm")
    from flare.features import extract_from_array
    d = tmp_path_factory.mktemp("alerts8")
    ev = A.event_array(A.detections(_candidates()))
    lc = list(extract_from_array(np.concatenate([ev, np.zeros((len(ev), 1), np.float32)], 1)))
    base = [f"flare_{n}" for n in lc] + [f"meta_{n}" for n in A.META_COLUMNS] + ["n_prefix_events", "k"]
    (d / "feature_names.json").write_text(json.dumps(dict(base=base, context=A.CONTEXT_COLUMNS)))
    rng = np.random.default_rng(0)
    quiet = dict(verbose=-1, num_leaves=4, min_data_in_leaf=2, num_threads=1)

    def fit(n_feat, n_class, name):
        X = rng.normal(size=(120, n_feat))
        y = np.arange(120) % n_class
        par = dict(quiet, objective="binary") if n_class == 2 else dict(quiet, objective="multiclass", num_class=n_class)
        lgb.train(par, lgb.Dataset(X, y), num_boost_round=3).save_model(str(d / f"{name}.txt"))

    for kind, nf in (("noctx", len(base)), ("ctx", len(base) + len(A.CONTEXT_COLUMNS))):
        for beta in ("0.5", "1.0"):
            for s in range(3):
                fit(nf, 8, f"flat_{kind}_b{beta}_s{s}")
                fit(nf, 4, f"hier_{kind}_b{beta}_family_s{s}")
                fit(nf, 2, f"hier_{kind}_b{beta}_StellarVariable_s{s}")
                fit(nf, 4, f"hier_{kind}_b{beta}_Supernova_s{s}")
    (d / "model_card.json").write_text(json.dumps(dict(
        name="test_bundle", classes=CLASSES, families=["NuclearVariable", "StellarVariable", "NuclearTransient", "Supernova"],
        heads={"StellarVariable": ["CVLike", "StellarVariable"], "Supernova": ["SNIa", "SESN", "HydrogenRichCC", "SLSN"]})))
    (d / "offsets.json").write_text(json.dumps(dict(classes=CLASSES, offsets=[0.0] * 8)))
    (d / "conformal.json").write_text(json.dumps({"alpha_0.1": dict(qhat=dict.fromkeys(CLASSES, 0.9)),
                                                   "alpha_0.2": dict(qhat=dict.fromkeys(CLASSES, 0.8))}))
    return d


def test_event_array_follows_the_training_layout():
    c = _candidates()
    det = A.detections(c)
    ev = A.event_array(det)
    assert ev.shape == (len(c), len(A.EVENT_COLUMNS))
    assert ev[0, 0] == 0 and np.all(np.diff(ev[:, 0]) > 0)                 # dt from the first alert
    assert np.allclose(ev[1:, 1], np.diff(ev[:, 0]), atol=1e-4)             # dt_prev
    assert set(ev[:, 2]) == {0.0, 1.0} and np.all(ev[:, 5:8].sum(1) == 1)   # band id and one-hot
    assert np.allclose(ev[:, 3], -0.4 * (det[:, 2] - A.ZP), atol=1e-5)      # log10 flux in micro-jansky
    g = ev[:, 2] == 0
    assert np.isfinite(ev[g, 8]).all() and np.isnan(ev[~g, 8]).all()        # g-r lives on the g rows
    assert np.isnan(ev[:, 10]).all() and ev[:, 13].sum() == 0               # no i band, no r-i


def test_unusable_candidates_are_dropped():
    c = _candidates(5) + [dict(jd=2460600.5, fid=2, magpsf=None, sigmapsf=0.1), dict(jd=2460601.5, fid=7, magpsf=19, sigmapsf=0.1)]
    assert len(A.detections(c)) == 5


def test_meta_vector_scales_position_and_marks_missing():
    c = _candidates()
    det = A.detections(c)
    m = dict(zip(A.META_COLUMNS, A.meta_vector(c[9], det)))
    assert m["ra"] == pytest.approx(150 / 180 - 1) and m["dec"] == pytest.approx(30 / 90)
    assert m["zpclrcov"] == A.MISSING                                       # absent key keeps the training sentinel
    assert m["n_photometry_total"] == 10 and m["n_photometry_fid_1"] == 5 and m["n_photometry_fid_3"] == 0
    assert m["age_sum_days"] == pytest.approx(0.75 * 9, abs=1e-3)
    assert m["peakmag_so_far"] == pytest.approx(det[:10, 2].min() - A.ZP, abs=1e-4)


def test_prefix_window_and_grid():
    assert A.prefix_window(5, 100) == (0, 6)
    assert A.prefix_window(500, 450) == (450 - A.MAX_EVENTS, 450)            # features stop at day 100 and at 384 alerts
    assert A.grid(1) == [] and A.grid(5) == [1, 2, 3, 4]
    g = A.grid(300)
    assert len(g) == 16 and g[-1] == 299 and g == sorted(g)


def test_context_vector_from_boom_cross_matches():
    xm = {"Gaia_DR3": [dict(distance_arcsec=0.4, parallax=2.0, parallax_error=0.5, pmra=3.0, pmdec=4.0, pmra_error=0.3,
                            pmdec_error=0.4, phot_g_mean_mag=18.2, ruwe=1.01)],
          "LSDR10": [dict(distance_arcsec=3.0, type="SER", flux_g=10.0, flux_r=20.0, flux_i=30.0, flux_z=40.0,
                          flux_w1=50.0, flux_w2=40.0, flux_w3=30.0, z_phot_median=0.05),
                     dict(distance_arcsec=1.0, type="PSF")],
          "AllWISE": [], "PS1_DR2": [dict(distance_arcsec=0.2, gMeanPSFMag=20.0, rMeanPSFMag=19.5, iMeanPSFMag=-999.0)]}
    v = dict(zip(A.CONTEXT_COLUMNS, A.context_vector(xm, peak=-5.0)))
    assert v["parallax_over_error"] == pytest.approx(4.0) and v["pm"] == pytest.approx(5.0)
    assert v["near_sep"] == pytest.approx(1.0) and v["near_ext"] == 0.0 and v["n_ext_30"] == 1.0
    assert v["host_sep"] == pytest.approx(3.0) and v["host_gr"] == pytest.approx(2.5 * math.log10(2.0), abs=1e-4)
    assert v["wise_sep"] == pytest.approx(3.0) and math.isfinite(v["w1"])    # forced WISE of the host when AllWISE is empty
    assert v["pos_gr"] == pytest.approx(0.5) and math.isnan(v["pos_i"])
    assert math.isfinite(v["M_pseudo"]) and all(math.isnan(v[c]) for c in ("host_ext", "pos_star", "pos_ndet"))
    assert np.isnan(A.context_vector(None)).all()


def test_predict_returns_probabilities_decision_and_set(bundle):
    clf = A.load(bundle)
    c = _candidates()
    out = clf.predict(c[-1], c[:-1])
    assert set(out["proba"]) == set(CLASSES) and sum(out["proba"].values()) == pytest.approx(1.0, abs=1e-6)
    assert out["label"] in CLASSES and out["n_detections"] == len(c) and out["context_columns_filled"] == 0
    assert all(k in CLASSES for k in out["prediction_set"])
    obj = clf.predict_object(c)
    assert sum(obj["proba"].values()) == pytest.approx(1.0, abs=1e-6) and obj["n_alerts_scored"] == len(c) - 1


def test_predict_uses_only_alerts_before_the_candidate(bundle):
    clf = A.load(bundle)
    c = _candidates()
    early = clf.predict(c[7], c)                    # later alerts in the history must not enter
    same = clf.predict(c[7], c[:7])
    assert early["n_detections"] == 8 and early["proba"] == same["proba"]


def test_offsets_move_the_decision(bundle):
    clf = A.load(bundle)
    p = np.full(8, 0.1); p[4] = 0.3
    assert clf.decide(p)["label"] == "SNIa"
    clf.offsets = np.array([0, 0, 0, 2.5, 0, 0, 0, 0.0])
    assert clf.decide(p)["label"] == "TDE"


def test_missing_bundle_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="FLARE_ALERTS_DIR"):
        A.load(tmp_path)


def test_skyportal_alert_block(bundle, monkeypatch):
    from flare import skyportal as S
    monkeypatch.setenv("FLARE_ALERTS_DIR", str(bundle))
    c = _candidates()
    out = S.alert_block("ZTF00test", {"alert_data": dict(candid=c[-1]["candid"], candidate=c[-1], prv_candidates=c[:-1], cross_matches={})})
    assert out["status"] == "ok" and out["label"] in CLASSES and out["candid"] == c[-1]["candid"]
    assert "alert classifier (14 alerts)" in S.alert_summary(out)
