# FLARE-Alert: classification at every alert

`flare.alerts` classifies a ZTF source each time an alert arrives, using only what a broker holds
at that moment: the alert candidate, the earlier alerts of the object and the catalogue cross
matches. It returns eight classes (NuclearAGN, CVLike, StellarVariable, TDE, SNIa, SESN,
HydrogenRichCC, SLSN), a decision and a 90% conformal prediction set. Cutouts are not read.

## Inputs

| block | columns | source |
|---|---|---|
| light curve | 160 FLARE features of the alerts so far (first 100 days, at most 384 alerts) | `candidate` + `prv_candidates` |
| alert | 36 values of the alert candidate and 10 summaries of the alert history | `candidate` |
| counters | number of alerts read, index of the alert | |
| context | 30 host and catalogue columns (Gaia DR3, LS DR10, AllWISE, PS1 DR2) | BOOM `cross_matches` |

One alert is one point of the light curve; alerts are not merged. Missing catalogues stay empty.

## Use

```python
from flare import alerts
clf = alerts.load()                                   # $FLARE_ALERTS_DIR or models/alerts8
out = clf.predict(candidate, prv_candidates, cross_matches)
out["label"], out["proba"], out["prediction_set"]

alerts.classify_boom("ZTF19acbzgog")                  # fetches the record from BOOM (BABAMUL_TOKEN)
```

```bash
flare alerts ZTF19acbzgog
```

The models (48 LightGBM files, 137 MB) are the release asset `flare_alerts8.tar.gz`: unpack it and
set `FLARE_ALERTS_DIR` to the `alerts8` folder, or place the folder in `models/`.

## SkyPortal

The analysis service runs the alert classifier when `analysis_parameters` contains
`"alerts": true`. The bridge can stage the BOOM record of the object in `alert_data`
(`candidate`, `prv_candidates`, `cross_matches`); without it the service reads the record from
BOOM with `BABAMUL_TOKEN`. The answer is added to the status message, to `results.alerts` and to
the annotations `flare_alert_class`, `flare_alert_p` and `flare_alert_set`. The six-class
light-curve classifier, the anomaly alarm and the forecast are unchanged.

## Model

`p = 0.5 * mean(12 flat models) + 0.5 * mean(12 hierarchical chains)`; a chain multiplies the
family probability (nuclear variable, stellar variable, nuclear transient, supernova) by the class
probability inside the family. The decision is `argmax(log p + offsets)` with class offsets fitted
on validation objects; the prediction set is class-conditional conformal. `model_card.json` in the
bundle records the training set, the test numbers and the caveats.
