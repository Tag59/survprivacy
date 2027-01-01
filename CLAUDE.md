# survprivacy

Privacy auditing for cancer prognosis models. Given a trained survival model and
the dataset it was trained on, the tool answers: which patients are exposed, by how
much, and what each countermeasure costs in predictive accuracy.

## Why this exists

Prognosis models (survival prediction from clinical and gene expression data) are
shared without their training data. Knolle et al., "Disparate privacy risks from
medical AI", Nature 2026 (doi:10.1038/s41586-026-10688-0), show that membership
inference risk must be measured patient by patient: averages hide individuals who can
be linked to the model with near certainty, often from under-represented groups.

Existing audit tools (DataConfessor, SACRO-ML, Privacy Meter, PANAME) target
classifiers. As of 2026-12-25 we found no tool that audits survival models patient by
patient. Write "we found no...", never "none exists": the search was not exhaustive.
Related work to read and cite before any novelty claim:

- Bonomi et al., JAMIA 2020, doi:10.1093/jamia/ocz195: each step of an exact survival
  curve can reveal a patient. Prior work for signal B, always cite it.
- medRxiv 10.1101/2024.10.09.24315159 (federated survival analysis, binning and DP;
  a search summary says it discusses membership inference; not read yet)
- arXiv 2412.05164 (DP Kaplan-Meier, with a membership inference evaluation)

## Ethics (must also be stated in the README)

- Defensive tool, run by the data holder on their own models before release.
- Open-access TCGA only, downloaded by script, never committed. No controlled-access
  data (dbGaP), ever.
- Per-patient audit reports are sensitive too: they are written to a git-ignored
  directory and never committed for real cohorts.

## Non-negotiable constraints

- Python 3.11+, PyTorch. Never assume CUDA: use `torch.device` and
  `torch.cuda.is_available()` (ROCm is exposed there through HIP). No `.cuda()`.
- Everything also runs on CPU, in reduced mode, on a synthetic cohort shipped with the
  repo. A contributor without a GPU installs the package, runs `pytest`, and gets a
  result in under 2 minutes.
- Apache-2.0. Code, comments, README and commit messages in English. Working notes in
  French in `docs/journal.md`.
- Tested modules are the source of truth. Notebooks are demos only.
- Seeds vary and are recorded. Every published number comes with its variance over at
  least 5 seeds. Never report a single run.
- Work on a branch, never directly on `main`.
- Commits carry the repository owner's Git identity only: no co-author trailer, no
  tool attribution in commits, PRs, issues or files.

## Methodological traps

1. **Never summarise an attack by its mean AUC.** Report TPR at 0.1% and 1% FPR. An AUC
   of 0.52 can hide ten patients who are identifiable with certainty.
2. **Shadow models must never have seen the audited patient.** In/out splits are an
   explicit, tested structure.
3. **Survival data are censored.** Analyse deceased and censored patients separately.
   This is probably a result in itself.
4. **The per-patient signal is not a confidence.** It derives from the individual
   contribution to the Cox partial likelihood. Document the choice in `docs/method.md`.

### Consequences checked on 2026-12-25

- **Traps 3 and 4 interact.** The contribution is
  `d_i * (eta_i - log(sum_{j in R(t_i)} exp(eta_j)))`, so it is exactly 0 for every
  censored patient (`d_i = 0`), member or not. It cannot be the only signal.
  Settled in M1: the main signal is V, the full log-likelihood with a smoothed baseline,
  `d_i * (log h0(t_i) + eta_i) - H0(t_i) * exp(eta_i)`. P (partial) is a comparison only.
- **The risk set R(t) comes from the training data**, which an attacker lacks. State
  the threat model and the reference population used for each signal.
- **A stored baseline hazard can leak by itself.** In lifelines 0.30.3, the index of
  `baseline_hazard_` is the exact set of training times, and its non-zero jumps are
  the exact event times. scikit-survival 0.28.0 stores all times too (Cox and forest).
  This is signal B, always reported apart from V.
- **LiRA uses R, the centred risk score, as its main signal** (V is a comparison). Shadows
  must have the training size of the audited model: otherwise the audit clears members.
  Always check that `exposure` is even over non-members.
- **TPR at 0.1% FPR needs enough non-members.** FLamby's TCGA-BRCA table has 1,096
  patients, 151 of them with an event. With 500 non-members, the smallest non-zero
  FPR is 0.2%. Always print the number of non-members, and print "not resolvable"
  rather than a number when it is below 1/FPR. Patient-by-shadow-model pairs are not
  independent: do not count them as if they were patients.
- **On TCGA, the SD over seeds is not the uncertainty**: seeds share the same patients.
  Always show `patient_standard_error` next to it.
- **Shadow networks need different random starts**, or the attack is not realistic.
- **DP-SGD assumes a per-example loss.** The Cox partial likelihood couples patients
  through risk sets, so Opacus on a standard DeepSurv loss does not give the stated
  guarantee. Settle this before M4 (a discrete-time loss is one candidate).

## Environment

- GPU: RX 7800 XT (gfx1101), WSL2 Ubuntu 24.04, ROCm 7.2.1, Python 3.12.
- PyTorch needs `HSA_ENABLE_DXG_DETECTION=1`; without it `is_available()` is False. It
  is exported in `~/.bashrc` after the interactive-shell guard, so scripts and
  non-interactive shells must set it themselves.
- Do not install this project in `~/ml-rocm`: that venv has pandas 3 and lifelines
  requires pandas < 3. Use a dedicated `.venv`.
- On Linux, the default PyPI `torch` pulls CUDA packages. CPU contributors and CI use
  the PyTorch CPU index.
- Cox with lifelines on half of a TCGA-sized cohort: about 0.2 s with 100 genes, 0.7 s with
  300, 8 s with 1,000 (invented data, one thread). Use 100 to 300 genes for shadow models.
- scikit-survival is GPL-3.0-or-later, lifelines is MIT. Keep the core on lifelines.

## Target architecture (built progressively)

- `survprivacy/data/`: synthetic cohort, then TCGA-BRCA by script, then Fed-TCGA-BRCA
- `survprivacy/models/`: CoxPH, DeepSurv, random survival forest, one common interface
- `survprivacy/attacks/`: per-patient threshold, LiRA, cheap atypicality screening
- `survprivacy/defenses/`: DP-SGD, early stopping, regularisation, feature grouping, each
  with its c-index cost
- `survprivacy/report/`: JSON and PDF, per-patient risk, breakdown by subgroup

## Milestones

- **M0** environment, skeleton, synthetic cohort, reference CoxPH, c-index, green CI
- **M1** per-patient threshold attack on CoxPH, TPR at low FPR, first figure
- **M2** LiRA with shadow models, then DeepSurv on real TCGA-BRCA
- **M3** analysis by subgroup and censoring status
- **M4** privacy/utility curve with DP-SGD
- **M5** federated extension

Do not start a milestone until the previous one is verified. M0, M1, M2a and M2b
are done. Current: **M2c, code complete**, to be merged through a pull request
(`docs/plan-m2.md`).

## Definition of done: run at the end of every task

A task is finished only when all three hold, with the command output shown:

1. **Tests.** `pytest` passes on CPU in under 2 minutes.
2. **Numbers.** Every published result (README, docs, figures) traces to a file in
   `results/` that lists at least 5 distinct seeds, the per-seed values, and the mean
   and standard deviation recomputed from them.
3. **No patient data.** No data file is tracked, no TCGA barcode (`TCGA-XX-XXXX`) or GDC
   UUID appears in any tracked file or in Git history, and `data/` and `reports/` are
   ignored. Results on real patients set `real_patients` and never describe a group of
   fewer than 10.

Figures go in `docs/figures/` and are saved with `survprivacy.figures.save_with_sources`,
which lets the check reject a figure older than its results.

`scripts/verify.sh` runs the three checks. If one fails or was skipped, say so.
