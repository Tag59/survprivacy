# Data

## Synthetic cohorts

`survprivacy.data.synthetic.generate_cohort` needs no download and is what tests, CI and
examples use. Contributing never requires real data.

## TCGA-BRCA

Breast cancer cohort from The Cancer Genome Atlas, open-access files only, fetched from the
NCI [Genomic Data Commons](https://gdc.cancer.gov) (GDC).

```bash
python -m survprivacy.data.gdc         # shows the plan, downloads nothing
python -m survprivacy.data.gdc --yes   # about 5 GB, into data/tcga-brca
```

An interrupted download picks up where it stopped. Every file is checked against the MD5 sum
published by the GDC, and `manifest.json` records the data release.

```python
from survprivacy.data.tcga import load_tcga

cohort, exclusions = load_tcga()
print(exclusions)
```

The first call reads every file, which takes about a minute. Later calls use a cache.

### Rules

These data describe real people, even without names.

- Never commit them. The script refuses a folder that Git would track, and `verify.sh`
  rejects data files, TCGA barcodes and GDC identifiers, including in Git history.
- Never try to find out who a patient is. Follow the
  [GDC data access policies](https://gdc.cancer.gov/access-data/data-access-policies).
- Never publish anything about one patient, or about a group of fewer than 10. Results
  marked `real_patients` are rejected if they do, or if they omit group sizes.
- Per-patient audit reports go to `reports/`, which Git ignores.

### How the cohort is built

- **Files.** One primary tumour expression file per patient. When there are several, frozen
  tissue is preferred to FFPE, then the first file identifier.
- **Outcome.** Days to death, or days to the last recorded contact for patients not known to
  have died. The last contact is the latest date over all follow-up records.
- **Stage.** That of the diagnosis the GDC marks as the primary disease. Other cancers,
  metastases and recurrences are listed too, sometimes with their own stage.
- **Covariates.** Age, stage from I to IV without subdivisions, and protein-coding genes as
  `log2(TPM + 1)`.
- **Exclusions**, counted in this order: no tumour expression, follow-up missing, follow-up
  not positive, age missing, stage missing or unusable (stage 0 and stage X included).
- **Groups** for later breakdowns: stage, age band, race as recorded by TCGA. A missing
  value is kept as "not reported". Molecular subtype is not in the GDC fields used here.

### Choosing genes without leaking

Wrap the model in `survprivacy.models.gene_selection.TopVarianceGenes`. It selects and scales
genes on the training patients only:

```python
from survprivacy.models import CoxPH
from survprivacy.models.gene_selection import TopVarianceGenes

model = TopVarianceGenes(CoxPH(penalizer=0.1), n_genes=100)
```

Doing this once on the whole cohort is a common shortcut. In an audit it is a mistake: the
patients meant to be outsiders would have helped to shape the model.
