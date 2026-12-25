# survprivacy

**Which patients does your cancer survival model expose?**

Models that predict cancer survival from clinical and gene expression data are shared
without their training data. That does not make them anonymous: a model can still reveal
that a given patient was in its training set. [Knolle et al. (Nature, 2026)][knolle]
showed on medical AI models that this risk must be measured patient by patient, because
averages hide the few people who can be identified almost with certainty.

Existing audit tools target classifiers. We found none that audits survival models
patient by patient. survprivacy aims to fill that gap: give it a trained survival model
and its training cohort, and it will report which patients are exposed, by how much, and
what each countermeasure costs in accuracy.

> **Status: early development.** The foundations work: synthetic cohort, reference Cox
> model, multi-seed benchmark. There is **no attack yet**, so the package cannot audit a
> model today. See the [roadmap](#roadmap).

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

Fit the reference model on a synthetic cohort:

```python
from survprivacy.data.split import random_split
from survprivacy.data.synthetic import generate_cohort
from survprivacy.metrics import concordance
from survprivacy.models import CoxPH

cohort = generate_cohort(n=400, seed=1)
train, out = random_split(cohort, seed=2).apply(cohort)
model = CoxPH().fit(train)
print(concordance(out, model.predict_risk(out.covariates)))
```

## Reference results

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
- [ ] **M1** Per-patient threshold attack on Cox models, TPR at low FPR
- [ ] **M2** LiRA with shadow models, DeepSurv, open-access TCGA-BRCA
- [ ] **M3** Risk by subgroup and by censoring status
- [ ] **M4** Privacy/utility curve with differentially private training
- [ ] **M5** Federated setting

## Contributing

Contributions are welcome, and none require a GPU: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Apache-2.0](LICENSE)

[knolle]: https://doi.org/10.1038/s41586-026-10688-0
