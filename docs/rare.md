# flare.rare: a score for classes outside the six

`flare.rare` ranks objects that belong to none of the six photometric classes of FLARE (SN_Ia, SN_CC, SLSN,
AGN, TDE, CV). It is a gradient-boosted model trained on spectroscopically classified classical novae in
nearby galaxies, LBV outbursts, luminous red novae, intermediate-luminosity red transients, Ca-rich
transients, fast blue optical transients and gamma-ray-burst afterglows, against objects of the six classes.

## Input

The record the BOOM broker keeps for a ZTF object, in one call: alert light curve, non-detections, forced
photometry, alert-packet context and cross-matches (NED with distances, Legacy Survey, PS1, Gaia DR3, WISE,
2MASS, GALEX, DESI, milliquas). TNS and VSX matches and the classifications stored in BOOM are not read. No
output of the FLARE classifier enters, so the score exists for every object with a BOOM record.

The leading feature is the peak absolute magnitude at the distance of the NED galaxy with the smallest
projected offset (about half of the gain of the model).

## Use

```python
from flare import rare
out = rare.score_boom("ZTF24abcdefg")     # needs BABAMUL_TOKEN; model from $FLARE_RARE_DIR or models/rare
```

```bash
flare rare ZTF24abcdefg
```

`out["score"]` lies between 0 and 1; `known_fraction_above` is the fraction of held-out objects of the six
classes that score at least as high; `flags` compares the score with the 1%, 2% and 5% levels of that
fraction; `drivers` lists the five features with the largest contribution to this score. In the SkyPortal
service, `analysis_parameters.rare=true` adds the score to the status message and to the annotations
(`flare_rare_score`, `flare_rare_known_fraction_above`); the default is off.

## Training

Every training object enters at seven epochs: its BOOM record cut at 0.5, 2, 4, 7, 14 and 30 days after the first
detection (alerts, non-detections and forced photometry after the cut are removed), and the complete record. The
model therefore sees known and rare objects at the same age, and the score of a young object does not depend on the
length of its alert history. Three quantities that BOOM reports only for the latest alert packet (`ndethist`,
`ncovhist`, the `stationary` flag) are not used.

## Performance

Training set: 11,398 ZTF objects with a BOOM record, 114 of them outside the six classes (64 novae, 11 Ca-rich,
11 FBOT, 9 ILRT, 8 afterglows, 6 LRN, 5 LBV). With the set split in two halves and each half scored by a model
trained on the other, the first 2% of the ranking contain 70% to 73% of the objects outside the six classes at every
epoch from 0.5 days to the complete light curve (77% to 80% in the first 5%). At 2 days the first 2% contain 60 of
64 novae, 5 of 6 LRNe, 4 of 5 LBVs, 5 of 9 ILRTs, 3 of 8 afterglows, 2 of 11 FBOTs and 2 of 11 Ca-rich transients.

On the 169 objects first detected within 30 days among the ZTF alerts of 2026-11-27 to 29 in BOOM, 8 score above
the 1% level of the known classes (4.7%).

## Scope

The score rests mainly on the peak absolute magnitude at the distance of the nearest NED galaxy, so it finds novae
and the intermediate-luminosity classes of nearby galaxies; afterglows, FBOTs and Ca-rich transients are found at a
much lower rate. The anomaly layer of FLARE, which uses no label of a rare class, remains the detector for classes
that have no labelled member. The training objects come from human-saved Fritz sources and the BTS sample; the rate
of known objects above a threshold on an unfiltered alert stream has to be measured on that stream.
