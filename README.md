# survprivacy

**Which patients does your cancer survival model expose?**

Models that predict cancer survival from clinical and gene expression data are shared
without their training data. That does not make them anonymous: a model can still reveal
that a given patient was in its training set. [Knolle et al. (Nature, 2026)][knolle]
showed on medical AI models that this risk must be measured patient by patient, because
averages hide the few people who can be identified almost with certainty.

Existing audit tools target classifiers. We found none that audits survival models
patient by patient. survprivacy aims to fill that gap: give it a trained survival model
and its training cohort, and it reports which patients are exposed and by how much. What
each countermeasure costs in accuracy will come next.

> **Status: early development.** Two attacks work on Cox models, measured on synthetic data
> only. A low score is **not** proof that a model is safe to release. See the
> [roadmap](#roadmap).

## First findings

On synthetic cohorts ([method](docs/method.md)):

- **A shared Cox model can expose its whole training set without any overfitting.** Models
  fitted by lifelines or scikit-survival store the exact follow-up time of every training
  patient. Bonomi et al. ([JAMIA, 2020][bonomi]) had shown this kind of leak for exact
  survival curves; it applies to the model objects people share.
- **Once those dates are removed, overfitted models still give patients away.** LiRA, which
  compares each patient with models trained with and without them, needs nothing but risk
  scores.
- **Deceased patients are the most exposed, but censored patients leak too.** A simpler
  attack, with one threshold for everyone, missed them completely.

![True positive rate against false positive rate for LiRA and the shared threshold](docs/figures/m2_lira.png)

For the most overfitted setting (100 genes, 86% censored), at 1% FPR. `k` is the number of
shadow models:

<!-- results:m2_lira_g100_c86 tpr_at_1pct_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_threshold_risk_deceased` | 0.038 ± 0.012 | 10 |
| `tpr_at_1pct_threshold_likelihood_deceased` | 0.176 ± 0.057 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.158 ± 0.058 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.287 ± 0.082 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.378 ± 0.083 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.383 ± 0.078 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_likelihood_censored` | 0.010 ± 0.001 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.038 ± 0.004 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.011 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.031 ± 0.004 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.036 ± 0.004 | 10 |

Range over seeds: unconverged_fits 0–5, patients_deceased 45–64, nonmember_pairs_deceased 2816–4096, patients_censored 336–355, nonmember_pairs_censored 21504–22784.
<!-- /results -->

Averages hide individuals. This is the share of patients flagged by at least half of the
models, among those trained on them (`in`) and those that were not (`out`):

<!-- results:m2_lira_g100_c86 share_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `share_flagged_half_the_time_in_deceased` | 0.427 ± 0.091 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.034 ± 0.005 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–5, patients_deceased 45–64, nonmember_pairs_deceased 2816–4096, patients_censored 336–355, nonmember_pairs_censored 21504–22784.
<!-- /results -->

## Ethics

This is a **defensive** tool. It is meant to be run by the people who hold the data, on
their own models, before releasing them.

- Only open-access TCGA data are used, downloaded by script and never committed. See
  [docs/data.md](docs/data.md).
- Controlled-access data (dbGaP) must never be used here, in code, issues or examples.
- A per-patient audit report is itself sensitive. Treat it like the cohort it describes.

## Quick start

Python 3.11 or later. No GPU and no download of patient data required.

```bash
git clone https://github.com/Tag59/survprivacy.git
cd survprivacy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Audit a Cox model trained on part of a synthetic cohort (about ten seconds):

```python
from survprivacy.attacks.lira import audit_model
from survprivacy.data.split import random_split
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import CoxPH

cohort = generate_cohort(n=400, n_genes=100, censoring=0.86, whole_days=True, seed=1)
split = random_split(cohort, out_fraction=0.5, seed=2)
train, _ = split.apply(cohort)

model = CoxPH().fit(train)
audit = audit_model(model, cohort, split, fit=CoxPH().fit, n_shadows=64, seed=3)
print(audit.sort_values("exposure").head(10))
```

`exposure` is the share of comparable non-members who look at least as much like training
patients. The closer to 0, the more the patient stands out. A few low values are expected by
chance alone, so compare with the patients the model never saw (`member` is False), which the
audit also returns. No held-out patients? Use `audit_recipe`.

## Reference model

Cox model on synthetic cohorts of 400 patients, 60% of them censored, 30% held out. Each
seed draws a new cohort and a new split. The oracle ranks held-out patients by their true
risk, so it is the best a model can do on average.

<!-- results:m0_coxph_synthetic -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.694 ± 0.026 | 10 |
| `c_index_test` | 0.676 ± 0.063 | 10 |
| `c_index_oracle` | 0.690 ± 0.060 | 10 |
<!-- /results -->

These numbers check the pipeline. They say nothing about real patients. Seeds and
per-seed values are in [`results/`](results/m0_coxph_synthetic.json); without `--seeds`,
`python -m survprivacy.benchmark` draws new ones.

## Roadmap

- [x] **M0** Synthetic cohort, reference Cox model, c-index over several seeds
- [x] **M1** Per-patient threshold attack on Cox models, TPR at low FPR
- [ ] **M2** LiRA with shadow models (done), open-access TCGA-BRCA loader (done), DeepSurv
- [ ] **M3** Risk by subgroup and by censoring status
- [ ] **M4** Privacy/utility curve with differentially private training
- [ ] **M5** Federated setting

## Contributing

Contributions are welcome, and none require a GPU: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Apache-2.0](LICENSE)

[knolle]: https://doi.org/10.1038/s41586-026-10688-0
[bonomi]: https://doi.org/10.1093/jamia/ocz195
