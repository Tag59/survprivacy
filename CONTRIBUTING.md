# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
scripts/verify.sh
```

`scripts/verify.sh` runs what CI runs: lint, format, tests, and the repository rules
below. It needs no GPU and should take seconds. On Windows, use WSL or Git Bash.

## Rules

**No patient data, ever.** Data files are rejected whatever they contain, and so are TCGA
barcodes and GDC identifiers (UUIDs), including in Git history. Need data in a test? Use
`survprivacy.data.synthetic.generate_cohort`. If you committed patient data by mistake, do
not push; if you already have, tell the maintainer at once.

**No number without its variance.** A published result is a JSON file in `results/`
covering at least 5 distinct seeds. To show it in a document, add

```
<!-- results:file_name_without_extension -->
pending
<!-- /results -->
```

and run `python scripts/repo_checks.py --update-tables`. Never type a metric by hand. A pattern after the file name keeps
only some metrics, for example `<!-- results:m1_threshold_g100_c86 tpr_at_1pct_* -->`.

Save figures to `docs/figures/` with `survprivacy.figures.save_with_sources`. It records
which result files they came from, and the check fails if those files change.

**No mean AUC as a headline.** Attacks are reported as TPR at 0.1% and 1% FPR, together
with the number of non-members, which limits the lowest FPR that can be measured.

**No hard-coded CUDA.** Use `torch.device` and `torch.cuda.is_available()`. Everything
must also run on CPU, and the whole test suite must stay under 2 minutes.

## Adding a survival model

Implement `fit` and `predict_risk` from `survprivacy.models.SurvivalModel`; a higher score
means an earlier expected death. `tests/test_models.py` shows what is expected. Tests that need
PyTorch are skipped without it; CI runs them in a separate job.

## Pull requests

Work on a branch, write the test first, and keep code, comments and commit messages in
English. Contributions are accepted under Apache-2.0.
