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

> **Status: early development.** A first attack works on Cox models, and has been measured
> on synthetic data only. It is a weak attack: a low score is **not** proof that a model is
> safe to release. See the [roadmap](#roadmap).

## First findings

On synthetic cohorts, with three membership signals ([method](docs/method.md)):

- **A shared Cox model can expose its whole training set without any overfitting.** Models
  fitted by lifelines store the exact follow-up time of every training patient. Everyone in
  the training set matches; others match only when they share a date by chance.
- **Deceased patients leak, censored patients barely do**, once those dates are smoothed
  away and if the model overfits.
- **The Cox partial likelihood is blind to censored patients.** Their contribution to
  it is always zero, so auditing with it alone would miss them entirely.

![True positive rate against false positive rate for each signal](docs/figures/m1_threshold.png)

For the most overfitted setting (100 genes, 86% censored), at 1% FPR:

<!-- results:m1_threshold_g100_c86 tpr_at_1pct_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_likelihood_deceased` | 0.170 ± 0.069 | 20 |
| `tpr_at_1pct_partial_deceased` | 0.020 ± 0.034 | 20 |
| `tpr_at_1pct_likelihood_censored` | 0.011 ± 0.008 | 20 |
| `tpr_at_1pct_partial_censored` | 0.000 ± 0.000 | 20 |

Range over seeds: unconverged_fits 0–1, members_deceased 22–49, nonmembers_deceased 1659–1686, members_censored 151–178, nonmembers_censored 10314–10341.
<!-- /results -->

Averages hide individuals. Over 100 models trained on random halves of a cohort, this is
the share of patients flagged at least half the time, when they were in the training half
(`in`) and when they were not (`out`):

<!-- results:m1_stability_g100_c86 share_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `share_flagged_half_the_time_in_deceased` | 0.167 ± 0.073 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.001 ± 0.002 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.001 ± 0.001 | 10 |

Range over seeds: unconverged_fits 0–6, patients_deceased 48–60, patients_censored 340–352.
<!-- /results -->

## Ethics

This is a **defensive** tool. It is meant to be run by the people who hold the data, on
their own models, before releasing them.

- Only open-access TCGA data will be used, downloaded by script and never committed.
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

Audit a Cox model trained on a synthetic cohort:

```python
from survprivacy.attacks.threshold import score_patients
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import CoxPH

pool = generate_cohort(n=5000, n_genes=100, censoring=0.86, whole_days=True, seed=1)
train = pool.subset(pool.patient_id[:200])
reference = pool.subset(pool.patient_id[200:])  # same population, never used for training

model = CoxPH().fit(train)
scores = score_patients(model, train, reference)
print(scores.sort_values("exposure").head())
```

`exposure` is the share of comparable non-members who look at least as much like training
patients. The closer to 0, the more the patient stands out. Read it as a ranking: among 200
patients, a few low values are expected by chance alone, especially for censored patients.
Use `survprivacy.attacks.stability.repeated_audit` to see who is flagged consistently.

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
- [ ] **M2** LiRA with shadow models, DeepSurv, open-access TCGA-BRCA
- [ ] **M3** Risk by subgroup and by censoring status
- [ ] **M4** Privacy/utility curve with differentially private training
- [ ] **M5** Federated setting

## Contributing

Contributions are welcome, and none require a GPU: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Apache-2.0](LICENSE)

[knolle]: https://doi.org/10.1038/s41586-026-10688-0
