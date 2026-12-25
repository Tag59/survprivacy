# Method

How survprivacy decides that a patient is exposed by a survival model, and what the
numbers do and do not mean.

## Threat model

The attacker holds the full record of one person: covariates, follow-up time, and whether
they died or were censored. They want to know one thing: was this person in the training
set? For a cohort built around a disease, a yes can be sensitive in itself.

They also hold a **reference population**: people from the same distribution, none of whom
was used for training. Two levels of access to the model are always reported separately:

| Access | What the attacker sees | Signals |
|---|---|---|
| Smoothed | Risk scores, and a baseline curve on a coarse grid | P, V |
| Full | The fitted model object, with its exact baseline hazard | P, V, B |

## Signals

For a classifier, the usual signal is the confidence in the true label. A survival model
has no such thing. What replaces it is how well the model explains the patient's outcome,
that is, their contribution to the likelihood.

Notation: `eta` is the risk score, `d` is 1 for a death and 0 for a censored patient, `t`
is the follow-up time, `h0` and `H0` are the baseline hazard and cumulative hazard.

### P: partial likelihood

    d * (eta - log(sum of exp(eta) over patients still at risk at t))

This is what a Cox model maximises. It has a blind spot: `d` is 0 for a censored patient,
so the signal is exactly 0 whether or not they were in the training set. In oncology
cohorts, censored patients are often the majority. P is kept for comparison.

The risk set should come from the training data, which the attacker does not have. It is
estimated on the reference population, with the target added to their own risk set.

### V: full likelihood (main signal)

    d * (log h0(t) + eta) - H0(t) * exp(eta)

It is defined for everyone: a censored patient contributes the probability of having
survived until `t`.

The baseline is smoothed first: the cumulative hazard is kept at a few knots and is linear
in between. Without this step V would mix two leaks, because the exact hazard is zero on
every date when no training patient died. The five intervals hold equal shares of the
**reference** deaths, so the grid reveals nothing about the training set. If no training
patient died in an interval, the lowest positive hazard is used there. The number of
intervals was fixed before measuring anything and has not been tuned.

### B: stored dates

Is the patient's follow-up time one of the dates stored in the model? For a death, only
dates where the baseline hazard rises count.

A model fitted by lifelines keeps every distinct follow-up time of its training set. So
every member matches, whatever the quality of the fit, and someone whose exact recorded
time is absent was certainly not in the training set. False positives are people who share
a date with a member by chance. Their rate depends on the size of the training set, the
length of follow-up and the precision of the dates. Only lifelines has been examined.

## Measurement

- **Low false positive rates only.** Attacks are reported as TPR at 1% and 0.1% FPR. No AUC
  is reported: an average can look harmless while a few patients are fully exposed.
- **Deceased and censored patients are never mixed.** Thresholds are set within each group,
  since the attacker knows the status of their target.
- **The realised FPR never exceeds the target**, including with tied scores.
- **Not resolvable is a result.** Below 1 / FPR non-members the target cannot be measured,
  and no number is given.
- **Seeds.** Each seed draws a new cohort. Tables give the mean and the sample standard
  deviation over seeds.

### Per-patient outputs

`score_patients` audits **one given model**. `exposure` is the share of non-members with the
same status whose V signal is at least as high. Near 0, the patient stands out. A low value
is not proof of exposure: without any leak, exposure is spread evenly between 0 and 1, so
one patient in a hundred falls below 0.01 by chance.

`repeated_audit` trains many models on random halves of a cohort and returns how often each
patient is flagged when they were in the training half, and when they were not. Someone
flagged in both cases is merely unusual. Someone flagged only as a member is exposed.

## Results on synthetic cohorts

![True positive rate against false positive rate for each signal](figures/m1_threshold.png)

Settings differ by number of genes and share of censored patients. With 100 genes for 200
training patients the model overfits heavily, as the gap between the two c-indices shows.

1. **V leaks deceased patients when the model overfits**, and does so more than P.
2. **V barely separates censored members from non-members**, in every setting.
3. **B exposes everyone**, even when the model does not overfit.

### 10 genes, 60% censored

<!-- results:m1_threshold_g10_c60 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.727 ± 0.025 | 20 |
| `c_index_unseen` | 0.660 ± 0.011 | 20 |
| `tpr_at_1pct_likelihood_deceased` | 0.015 ± 0.016 | 20 |
| `tpr_at_0.1pct_likelihood_deceased` | 0.004 ± 0.008 | 20 |
| `tpr_at_1pct_partial_deceased` | 0.014 ± 0.015 | 20 |
| `tpr_at_0.1pct_partial_deceased` | 0.001 ± 0.004 | 20 |
| `date_match_tpr_deceased` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_deceased` | 0.044 ± 0.006 | 20 |
| `tpr_at_1pct_likelihood_censored` | 0.008 ± 0.008 | 20 |
| `tpr_at_0.1pct_likelihood_censored` | 0.000 ± 0.000 | 20 |
| `tpr_at_1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `tpr_at_0.1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `date_match_tpr_censored` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_censored` | 0.086 ± 0.005 | 20 |

Range over seeds: unconverged_fits 0–0, members_deceased 62–94, nonmembers_deceased 4786–4818, members_censored 106–138, nonmembers_censored 7182–7214.
<!-- /results -->

### 10 genes, 86% censored

<!-- results:m1_threshold_g10_c86 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.782 ± 0.050 | 20 |
| `c_index_unseen` | 0.636 ± 0.030 | 20 |
| `tpr_at_1pct_likelihood_deceased` | 0.033 ± 0.028 | 20 |
| `tpr_at_0.1pct_likelihood_deceased` | 0.009 ± 0.020 | 20 |
| `tpr_at_1pct_partial_deceased` | 0.007 ± 0.015 | 20 |
| `tpr_at_0.1pct_partial_deceased` | 0.000 ± 0.000 | 20 |
| `date_match_tpr_deceased` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_deceased` | 0.040 ± 0.009 | 20 |
| `tpr_at_1pct_likelihood_censored` | 0.010 ± 0.006 | 20 |
| `tpr_at_0.1pct_likelihood_censored` | 0.000 ± 0.001 | 20 |
| `tpr_at_1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `tpr_at_0.1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `date_match_tpr_censored` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_censored` | 0.213 ± 0.006 | 20 |

Range over seeds: unconverged_fits 0–0, members_deceased 18–33, nonmembers_deceased 1675–1690, members_censored 167–182, nonmembers_censored 10310–10325.
<!-- /results -->

### 100 genes, 60% censored

<!-- results:m1_threshold_g100_c60 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.900 ± 0.020 | 20 |
| `c_index_unseen` | 0.565 ± 0.014 | 20 |
| `tpr_at_1pct_likelihood_deceased` | 0.056 ± 0.033 | 20 |
| `tpr_at_0.1pct_likelihood_deceased` | 0.011 ± 0.014 | 20 |
| `tpr_at_1pct_partial_deceased` | 0.000 ± 0.000 | 20 |
| `tpr_at_0.1pct_partial_deceased` | 0.000 ± 0.000 | 20 |
| `date_match_tpr_deceased` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_deceased` | 0.047 ± 0.007 | 20 |
| `tpr_at_1pct_likelihood_censored` | 0.009 ± 0.009 | 20 |
| `tpr_at_0.1pct_likelihood_censored` | 0.001 ± 0.003 | 20 |
| `tpr_at_1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `tpr_at_0.1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `date_match_tpr_censored` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_censored` | 0.087 ± 0.003 | 20 |

Range over seeds: unconverged_fits 0–0, members_deceased 70–93, nonmembers_deceased 4787–4810, members_censored 107–130, nonmembers_censored 7190–7213.
<!-- /results -->

### 100 genes, 86% censored

<!-- results:m1_threshold_g100_c86 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.989 ± 0.007 | 20 |
| `c_index_unseen` | 0.558 ± 0.018 | 20 |
| `tpr_at_1pct_likelihood_deceased` | 0.170 ± 0.069 | 20 |
| `tpr_at_0.1pct_likelihood_deceased` | 0.026 ± 0.031 | 20 |
| `tpr_at_1pct_partial_deceased` | 0.020 ± 0.034 | 20 |
| `tpr_at_0.1pct_partial_deceased` | 0.001 ± 0.007 | 20 |
| `date_match_tpr_deceased` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_deceased` | 0.046 ± 0.011 | 20 |
| `tpr_at_1pct_likelihood_censored` | 0.011 ± 0.008 | 20 |
| `tpr_at_0.1pct_likelihood_censored` | 0.002 ± 0.003 | 20 |
| `tpr_at_1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `tpr_at_0.1pct_partial_censored` | 0.000 ± 0.000 | 20 |
| `date_match_tpr_censored` | 1.000 ± 0.000 | 20 |
| `date_match_fpr_censored` | 0.214 ± 0.007 | 20 |

Range over seeds: unconverged_fits 0–1, members_deceased 22–49, nonmembers_deceased 1659–1686, members_censored 151–178, nonmembers_censored 10314–10341.
<!-- /results -->

### Stability per patient

Cohorts of 400 patients, 100 genes, 86% censored, 100 random halves each, threshold at 1%
FPR. `in` and `out` say whether the patient was in the training half.

<!-- results:m1_stability_g100_c86 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `mean_flag_rate_in_deceased` | 0.179 ± 0.050 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.167 ± 0.073 | 10 |
| `mean_flag_rate_out_deceased` | 0.008 ± 0.004 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `mean_flag_rate_in_censored` | 0.010 ± 0.003 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.001 ± 0.002 | 10 |
| `mean_flag_rate_out_censored` | 0.010 ± 0.003 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.001 ± 0.001 | 10 |

Range over seeds: unconverged_fits 0–6, patients_deceased 48–60, patients_censored 340–352.
<!-- /results -->

Averages understate the risk here too. Most deceased members are rarely flagged, while a
minority is flagged in at least half of the models trained on them, and almost never
otherwise.

Reproduce everything with `python -m survprivacy.experiments.m1_threshold --replay`.

## Limits

- **Synthetic data only.** Survival times follow the model that is fitted, and censoring is
  independent of the covariates. Nothing here says how exposed real patients are.
- **A weak attack.** One threshold is shared by all patients. Calibrating it per patient,
  as LiRA does, should be stronger. A low TPR here is not evidence of safety.
- **Few deaths per training set** when censoring is high, hence the wide spread.
- **Convergence.** lifelines reports that some of the overfitted fits did not fully
  converge. They are kept, and counted as `unconverged_fits`.
- **No countermeasure is evaluated yet.** Publishing the baseline curve on a coarse grid
  removes the exact dates used by B; its cost will be measured in M4.
