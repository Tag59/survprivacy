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

> **Status: early development.** Two attacks work on Cox and DeepSurv models, measured on
> synthetic cohorts and on TCGA-BRCA. A low score is **not** proof that a model is safe to
> release. See the [roadmap](#roadmap).

## First findings

Details and limits are in [docs/method.md](docs/method.md).

- **Models trained on real breast cancer patients give many of them away.** LiRA compares
  each patient with models trained with and without them, and needs nothing but risk scores.
  The more a model overfits, the more it leaks.
- **Here, more accurate also meant more private.** Of the four models tried on TCGA-BRCA, the
  simplest ranked unseen patients best and leaked least. Adding genes, or a neural network,
  made both worse.
- **Deceased patients are the most exposed, but censored patients leak too.** A simpler
  attack, with one threshold for everyone, missed them completely.
- **A shared Cox model can expose its whole training set without any overfitting.** Models
  fitted by lifelines or scikit-survival store the exact follow-up time of every training
  patient. Bonomi et al. ([JAMIA, 2020][bonomi]) had shown this kind of leak for exact
  survival curves; it applies to the model objects people share.

![True positive rate against false positive rate on TCGA-BRCA, for Cox and DeepSurv](docs/figures/m2_tcga.png)

LiRA on TCGA-BRCA, for the least and the most overfitted of the four models. `k127` means 127
shadow models.

Cox, 100 genes:

<!-- results:m2_tcga_cox_g100 *_k127_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.125 ± 0.006 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.030 ± 0.004 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_deceased` | 0.014 ± 0.000 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.021 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.004 ± 0.001 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_censored` | 0.003 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–0, patients_deceased 139–139, nonmember_pairs_deceased 8960–8960, patients_censored 909–909, nonmember_pairs_censored 58112–58112.
<!-- /results -->

DeepSurv, 300 genes:

<!-- results:m2_tcga_deepsurv_g300 *_k127_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.677 ± 0.009 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.435 ± 0.029 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_deceased` | 0.035 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.079 ± 0.002 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.032 ± 0.002 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_censored` | 0.008 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–0, patients_deceased 139–139, nonmember_pairs_deceased 8960–8960, patients_censored 909–909, nonmember_pairs_censored 58112–58112.
<!-- /results -->

There is only one real cohort, so the seeds share their patients and **the ± understates the
uncertainty**. The `patient_standard_error` rows give the one that comes from having few
patients. Neither says how another hospital's model would behave.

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

DeepSurv also needs PyTorch: `pip install -e ".[deep]"`. On Linux this pulls large CUDA
packages by default. For a CPU, run
`pip install torch --index-url https://download.pytorch.org/whl/cpu` first. For an AMD GPU,
install the ROCm build first.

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
- [x] **M2** LiRA with shadow models, DeepSurv, open-access TCGA-BRCA
- [ ] **M3** Risk by subgroup and by censoring status
- [ ] **M4** Privacy/utility curve with differentially private training
- [ ] **M5** Federated setting

## Contributing

Contributions are welcome, and none require a GPU: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Apache-2.0](LICENSE)

[knolle]: https://doi.org/10.1038/s41586-026-10688-0
[bonomi]: https://doi.org/10.1093/jamia/ocz195
