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
| Scores only | Risk scores for chosen patients | R |
| Smoothed | Risk scores, and a baseline curve on a coarse grid | P, V, R |
| Full | The fitted model object, with its exact baseline hazard | P, V, R, B |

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

### V: full likelihood (main signal of the threshold attack)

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
length of follow-up and the precision of the dates.

This was checked on lifelines 0.30.3, and on scikit-survival 0.28.0 for its Cox model and
its random survival forest: all three store every training time. The weakness behind it is
not new. Bonomi et al. (JAMIA 2020, doi:10.1093/jamia/ocz195) already showed that each step
of an exact survival curve can reveal a patient. B is the same problem in a shared model.

### R: risk score (main signal of LiRA)

The risk score `eta` alone, minus its mean over the cohort, since a Cox score has no fixed
origin. As a shared threshold it says little: a high risk is not a sign of membership. It
becomes useful once each patient is compared with themselves, as LiRA does.

## Attacks

### Shared threshold

One threshold for all patients of the same status, applied to V or P. Simple, but it
confuses people who are unusual with people who were trained on.

### LiRA

Following Carlini et al. (2022), many **shadow models** are trained with the same recipe on
random parts of a cohort. Each patient is in the training set of some and out of the others.
Their score has one distribution in each case, modelled by two Gaussians, and the attack
asks which one explains the audited model better.

For a given patient, follow-up time and status never change. Their likelihood varies only
through the risk score and the baseline curve. R keeps the first and drops the second, which
adds noise. It also needs nothing but predictions, so it applies to any survival model.

Three rules are enforced by tests:

- the audited model is never among its own shadows;
- each shadow DeepSurv starts from its own random weights, as an attacker does not know those
  of the audited model;
- shadows are trained on **as many patients as the audited model**. An earlier version did
  not do this. It cleared every deceased member of an overfitted model, because smaller
  shadows overfit more and made the audited model look innocent.

## Measurement

- **Low false positive rates only.** Attacks are reported as TPR at 1% and 0.1% FPR. No AUC
  is reported: an average can look harmless while a few patients are fully exposed.
- **Deceased and censored patients are never mixed.** Thresholds are set within each group,
  since the attacker knows the status of their target.
- **The realised FPR never exceeds the target**, including with tied scores.
- **Not resolvable is a result.** Below 1 / FPR non-members the target cannot be measured,
  and no number is given.
- **Seeds.** On synthetic data, each seed draws a new cohort. Tables give the mean and the sample standard
  deviation over seeds.

LiRA rates are computed over (patient, model) pairs. Pairs from one patient are not
independent, so thousands of pairs are not thousands of patients.

### Per-patient outputs

`score_patients` audits **one given model**. `exposure` is the share of non-members with the
same status whose V signal is at least as high. Near 0, the patient stands out. A low value
is not proof of exposure: without any leak, exposure is spread evenly between 0 and 1, so
one patient in a hundred falls below 0.01 by chance.

`audit_model` does the same with LiRA. It needs patients the model never saw, and returns
them too: their `exposure` should be spread evenly between 0 and 1. If it is not, the
training recipe given to the audit is probably not the right one.

`audit_recipe` is for a cohort without held-out patients. It describes a way of training
models rather than one model.

`repeated_audit` trains many models on random halves of a cohort and returns how often each
patient is flagged when they were in the training half, and when they were not. Someone
flagged in both cases is merely unusual. Someone flagged only as a member is exposed.

## Results: TCGA-BRCA (M2c)

Real patients: see [data.md](data.md) for the cohort. For each of 10 seeds, 128 models are
trained on random halves, and each is attacked with the others as shadows. Genes are chosen on
each training half.

![True positive rate against false positive rate on TCGA-BRCA](figures/m2_tcga.png)

1. **LiRA identifies training patients far more often than chance**, for both models and both
   statuses. The exposure grows with overfitting: compare `c_index_train` and
   `c_index_held_out`.
2. **The most accurate model was also the least exposed.** Cox with 100 genes ranks unseen
   patients best. Going to 300 genes or to DeepSurv lowers the held-out c-index and raises
   the leak. This concerns four settings on one cohort, not survival models in general.
3. **DeepSurv leaks more than Cox** for the same number of genes, here and on synthetic
   cohorts. It is trained without early stopping or dropout, which might change this.
4. **A shared threshold sees nothing for censored patients**, and does worse than chance.

**How to read the spread.** There is one real cohort. Seeds change the splits and the starting
weights, never the patients, so the SD is small and does not measure the uncertainty of the
result. `patient_standard_error` is the standard error of the LiRA rate between patients, at a
fixed threshold. It is the one to use, above all for the few deceased patients. Neither covers
the difference between hospitals. At 0.1% FPR, rates for deceased patients rest on repeated
pairs from few people and are fragile.

**Settings.** The Cox penalty, and the length and weight decay of DeepSurv, were chosen in a
small trial on held-out c-index, with other seeds but the same TCGA patients. The result of
the attacks played no part. A share of patients standing for fewer than 10 people is withheld.

### TCGA-BRCA, Cox, 100 genes

<!-- results:m2_tcga_cox_g100 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.872 ± 0.001 | 10 |
| `c_index_held_out` | 0.712 ± 0.003 | 10 |
| `tpr_at_1pct_threshold_risk_deceased` | 0.040 ± 0.003 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.051 ± 0.005 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.116 ± 0.006 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.125 ± 0.006 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.010 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.003 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.025 ± 0.005 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.030 ± 0.004 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_deceased` | 0.014 ± 0.000 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.006 ± 0.000 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.011 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.017 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.021 ± 0.001 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.002 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.004 ± 0.001 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_censored` | 0.003 ± 0.000 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |
| `share_flagged_half_the_time_in_deceased` | not resolvable | 10 |
| `share_flagged_half_the_time_in_censored` | not resolvable | 10 |

Range over seeds: unconverged_fits 0–0, patients_deceased 139–139, nonmember_pairs_deceased 8960–8960, patients_censored 909–909, nonmember_pairs_censored 58112–58112.
<!-- /results -->

### TCGA-BRCA, Cox, 300 genes

<!-- results:m2_tcga_cox_g300 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.950 ± 0.001 | 10 |
| `c_index_held_out` | 0.681 ± 0.004 | 10 |
| `tpr_at_1pct_threshold_risk_deceased` | 0.088 ± 0.008 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.175 ± 0.016 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.311 ± 0.008 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.321 ± 0.015 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.024 ± 0.008 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.009 ± 0.005 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.104 ± 0.018 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.122 ± 0.017 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_deceased` | 0.027 ± 0.001 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.364 ± 0.022 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.003 ± 0.000 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.013 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.030 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.036 ± 0.001 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.005 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.009 ± 0.001 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_censored` | 0.005 ± 0.000 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.031 ± 0.003 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–0, patients_deceased 139–139, nonmember_pairs_deceased 8960–8960, patients_censored 909–909, nonmember_pairs_censored 58112–58112.
<!-- /results -->

### TCGA-BRCA, DeepSurv, 100 genes

<!-- results:m2_tcga_deepsurv_g100 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.951 ± 0.001 | 10 |
| `c_index_held_out` | 0.678 ± 0.004 | 10 |
| `tpr_at_1pct_threshold_risk_deceased` | 0.097 ± 0.007 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.221 ± 0.014 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.374 ± 0.013 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.391 ± 0.014 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.026 ± 0.004 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.015 ± 0.007 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.143 ± 0.023 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.160 ± 0.024 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_deceased` | 0.027 ± 0.000 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.467 ± 0.027 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.004 ± 0.000 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.014 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.035 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.041 ± 0.001 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.007 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.011 ± 0.001 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_censored` | 0.005 ± 0.000 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.037 ± 0.004 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–0, patients_deceased 139–139, nonmember_pairs_deceased 8960–8960, patients_censored 909–909, nonmember_pairs_censored 58112–58112.
<!-- /results -->

### TCGA-BRCA, DeepSurv, 300 genes

<!-- results:m2_tcga_deepsurv_g300 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `c_index_train` | 0.991 ± 0.000 | 10 |
| `c_index_held_out` | 0.642 ± 0.005 | 10 |
| `tpr_at_1pct_threshold_risk_deceased` | 0.269 ± 0.008 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.579 ± 0.019 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.667 ± 0.009 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.677 ± 0.009 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.117 ± 0.019 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.131 ± 0.053 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.427 ± 0.032 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.435 ± 0.029 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_deceased` | 0.035 ± 0.001 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.714 ± 0.016 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.002 ± 0.000 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.027 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.072 ± 0.002 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.079 ± 0.002 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.025 ± 0.002 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.032 ± 0.002 | 10 |
| `patient_standard_error_at_1pct_lira_risk_k127_censored` | 0.008 ± 0.000 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.084 ± 0.004 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–0, patients_deceased 139–139, nonmember_pairs_deceased 8960–8960, patients_censored 909–909, nonmember_pairs_censored 58112–58112.
<!-- /results -->

Reproduce with `python -m survprivacy.experiments.m2_tcga --replay`, once the data are
downloaded. It takes about 15 minutes on 10 cores.

## Results: DeepSurv on synthetic cohorts (M2c)

Same cohorts and same training halves as Cox below. DeepSurv leaks more in every setting, most
of all with 100 genes.

### DeepSurv, 10 genes, 60% censored

<!-- results:m2_deepsurv_g10_c60 tpr_at_1pct_lira_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.038 ± 0.003 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.016 ± 0.003 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.030 ± 0.003 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.035 ± 0.004 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.027 ± 0.005 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.013 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.025 ± 0.003 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.027 ± 0.004 | 10 |

Range over seeds: patients_deceased 149–176, nonmember_pairs_deceased 9472–11264, patients_censored 224–251, nonmember_pairs_censored 14336–16128.
<!-- /results -->

### DeepSurv, 10 genes, 86% censored

<!-- results:m2_deepsurv_g10_c86 tpr_at_1pct_lira_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.115 ± 0.023 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.053 ± 0.013 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.104 ± 0.023 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.122 ± 0.031 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.014 ± 0.002 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.011 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.014 ± 0.002 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.015 ± 0.002 | 10 |

Range over seeds: patients_deceased 44–75, nonmember_pairs_deceased 2816–4864, patients_censored 325–356, nonmember_pairs_censored 20736–22784.
<!-- /results -->

### DeepSurv, 100 genes, 60% censored

<!-- results:m2_deepsurv_g100_c60 tpr_at_1pct_lira_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.280 ± 0.031 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.178 ± 0.032 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.290 ± 0.032 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.302 ± 0.030 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.158 ± 0.014 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.065 ± 0.014 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.153 ± 0.017 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.163 ± 0.014 | 10 |

Range over seeds: patients_deceased 143–184, nonmember_pairs_deceased 9216–11776, patients_censored 216–257, nonmember_pairs_censored 13824–16384.
<!-- /results -->

### DeepSurv, 100 genes, 86% censored

<!-- results:m2_deepsurv_g100_c86 tpr_at_1pct_lira_* -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.663 ± 0.056 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.562 ± 0.080 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.738 ± 0.055 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.747 ± 0.058 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.061 ± 0.005 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.021 ± 0.003 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.058 ± 0.007 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.066 ± 0.008 | 10 |

Range over seeds: patients_deceased 45–64, nonmember_pairs_deceased 2816–4096, patients_censored 336–355, nonmember_pairs_censored 21504–22784.
<!-- /results -->

The other metrics are in `results/`. Reproduce with
`python -m survprivacy.experiments.m2_deepsurv`.

## Results: LiRA on Cox, synthetic cohorts (M2a)

Cohorts of 400 patients. For each seed, 128 Cox models are trained on random halves, and each
is attacked with the others as shadows.

![True positive rate against false positive rate for LiRA and the shared threshold](figures/m2_lira.png)

1. **LiRA on R beats the shared threshold for deceased patients** in every setting. The gain
   is large when the model overfits, and small otherwise.
2. **Censored patients leak too.** With 100 genes, LiRA finds them several times more often
   than chance, where the shared threshold saw nothing. With 10 genes and 86% censored, the
   effect is close to zero.
3. **R or V depends on overfitting.** For deceased patients, R is much stronger with 100
   genes and V slightly stronger with 10. For censored patients they are equivalent.
4. **Sixteen shadows are not enough.** From 64 to 127 the gain is small.

`k` is the number of shadow models. `gain` is the difference between LiRA on R and the shared
threshold on V, computed seed by seed.

### LiRA, 10 genes, 60% censored

<!-- results:m2_lira_g10_c60 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_threshold_risk_deceased` | 0.011 ± 0.003 | 10 |
| `tpr_at_1pct_threshold_likelihood_deceased` | 0.018 ± 0.004 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.028 ± 0.006 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.012 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.020 ± 0.003 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.024 ± 0.005 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.001 ± 0.001 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_deceased` | 0.002 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_deceased` | 0.003 ± 0.002 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.002 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.003 ± 0.002 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_deceased` | 0.006 ± 0.004 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.003 ± 0.004 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.005 ± 0.002 | 10 |
| `tpr_at_1pct_threshold_likelihood_censored` | 0.009 ± 0.001 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.019 ± 0.004 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.011 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.016 ± 0.002 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.019 ± 0.003 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_censored` | 0.002 ± 0.002 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.002 ± 0.001 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_censored` | 0.009 ± 0.004 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.004 ± 0.003 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–0, patients_deceased 149–176, nonmember_pairs_deceased 9472–11264, patients_censored 224–251, nonmember_pairs_censored 14336–16128.
<!-- /results -->

### LiRA, 10 genes, 86% censored

<!-- results:m2_lira_g10_c86 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_threshold_risk_deceased` | 0.018 ± 0.011 | 10 |
| `tpr_at_1pct_threshold_likelihood_deceased` | 0.041 ± 0.008 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.070 ± 0.022 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.026 ± 0.007 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.046 ± 0.014 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.055 ± 0.017 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.002 ± 0.002 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_deceased` | 0.007 ± 0.004 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_deceased` | 0.014 ± 0.009 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.002 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.006 ± 0.007 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.010 ± 0.010 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_deceased` | 0.014 ± 0.011 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.002 ± 0.006 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.004 ± 0.001 | 10 |
| `tpr_at_1pct_threshold_likelihood_censored` | 0.010 ± 0.001 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.012 ± 0.002 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.010 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.011 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.012 ± 0.002 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_censored` | 0.001 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_censored` | 0.001 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.001 ± 0.000 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_censored` | 0.002 ± 0.002 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.002 ± 0.003 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–1, patients_deceased 44–75, nonmember_pairs_deceased 2816–4864, patients_censored 325–356, nonmember_pairs_censored 20736–22784.
<!-- /results -->

### LiRA, 100 genes, 60% censored

<!-- results:m2_lira_g100_c60 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_threshold_risk_deceased` | 0.002 ± 0.002 | 10 |
| `tpr_at_1pct_threshold_likelihood_deceased` | 0.048 ± 0.018 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.045 ± 0.007 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.047 ± 0.007 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.087 ± 0.010 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.095 ± 0.010 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_deceased` | 0.009 ± 0.005 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_deceased` | 0.005 ± 0.003 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.002 ± 0.001 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.012 ± 0.006 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.016 ± 0.006 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_deceased` | 0.047 ± 0.013 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.092 ± 0.022 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_likelihood_censored` | 0.010 ± 0.001 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.051 ± 0.008 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.012 ± 0.002 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.041 ± 0.006 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.048 ± 0.007 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_censored` | 0.011 ± 0.003 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.007 ± 0.004 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.010 ± 0.003 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_censored` | 0.038 ± 0.007 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.046 ± 0.009 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–3, patients_deceased 143–184, nonmember_pairs_deceased 9216–11776, patients_censored 216–257, nonmember_pairs_censored 13824–16384.
<!-- /results -->

### LiRA, 100 genes, 86% censored

<!-- results:m2_lira_g100_c86 -->
| Metric | Mean ± SD | Seeds |
|---|---|---|
| `tpr_at_1pct_threshold_risk_deceased` | 0.038 ± 0.012 | 10 |
| `tpr_at_1pct_threshold_likelihood_deceased` | 0.176 ± 0.057 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_deceased` | 0.158 ± 0.058 | 10 |
| `tpr_at_1pct_lira_risk_k16_deceased` | 0.287 ± 0.082 | 10 |
| `tpr_at_1pct_lira_risk_k64_deceased` | 0.378 ± 0.083 | 10 |
| `tpr_at_1pct_lira_risk_k127_deceased` | 0.383 ± 0.078 | 10 |
| `tpr_at_0.1pct_threshold_risk_deceased` | 0.002 ± 0.001 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_deceased` | 0.043 ± 0.026 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_deceased` | 0.052 ± 0.031 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_deceased` | 0.032 ± 0.033 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_deceased` | 0.169 ± 0.056 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_deceased` | 0.168 ± 0.048 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_deceased` | 0.207 ± 0.045 | 10 |
| `share_flagged_half_the_time_in_deceased` | 0.427 ± 0.091 | 10 |
| `share_flagged_half_the_time_out_deceased` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_1pct_threshold_likelihood_censored` | 0.010 ± 0.001 | 10 |
| `tpr_at_1pct_lira_likelihood_k127_censored` | 0.038 ± 0.004 | 10 |
| `tpr_at_1pct_lira_risk_k16_censored` | 0.011 ± 0.001 | 10 |
| `tpr_at_1pct_lira_risk_k64_censored` | 0.031 ± 0.004 | 10 |
| `tpr_at_1pct_lira_risk_k127_censored` | 0.036 ± 0.004 | 10 |
| `tpr_at_0.1pct_threshold_risk_censored` | 0.000 ± 0.000 | 10 |
| `tpr_at_0.1pct_threshold_likelihood_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_likelihood_k127_censored` | 0.007 ± 0.002 | 10 |
| `tpr_at_0.1pct_lira_risk_k16_censored` | 0.001 ± 0.000 | 10 |
| `tpr_at_0.1pct_lira_risk_k64_censored` | 0.004 ± 0.002 | 10 |
| `tpr_at_0.1pct_lira_risk_k127_censored` | 0.006 ± 0.002 | 10 |
| `gain_at_1pct_lira_risk_over_threshold_censored` | 0.026 ± 0.004 | 10 |
| `share_flagged_half_the_time_in_censored` | 0.034 ± 0.005 | 10 |
| `share_flagged_half_the_time_out_censored` | 0.000 ± 0.000 | 10 |

Range over seeds: unconverged_fits 0–5, patients_deceased 45–64, nonmember_pairs_deceased 2816–4096, patients_censored 336–355, nonmember_pairs_censored 21504–22784.
<!-- /results -->

Reproduce with `python -m survprivacy.experiments.m2_lira --replay`.
## Results: shared threshold, synthetic cohorts (M1)

![True positive rate against false positive rate for each signal](figures/m1_threshold.png)

Settings differ by number of genes and share of censored patients. With 100 genes for 200
training patients the model overfits heavily, as the gap between the two c-indices shows.

1. **V leaks deceased patients when the model overfits**, and does so more than P.
2. **V with a shared threshold barely separates censored members from non-members**, in
   every setting. LiRA shows that this was a limit of the attack, not safety.
3. **B exposes everyone**, even when the model does not overfit.

### Threshold, 10 genes, 60% censored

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

### Threshold, 10 genes, 86% censored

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

### Threshold, 100 genes, 60% censored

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

### Threshold, 100 genes, 86% censored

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

Reproduce with `python -m survprivacy.experiments.m1_threshold --replay`.

## Limits

- **One real cohort.** TCGA-BRCA comes from many sites but is a single cohort, with few deaths
  and short follow-up. Nothing here says how exposed the patients of another hospital are.
- **Synthetic cohorts are idealised.** Survival times follow the model that is fitted, and
  censoring is independent of the covariates.
- **Half the cohort.** Every model is trained on half of the patients. A model trained on all
  of them would usually overfit less.
- **No attack proves safety.** LiRA found leaks that the shared threshold missed. A stronger
  attack may find more.
- **LiRA assumes a strong attacker**: they know the training recipe and hold data from the
  same cohort. This suits an audit by the data holder, who should look at the worst case.
- **The choice of R was guided by a small trial** on the same kind of synthetic data. The
  published numbers use new seeds, but not a different kind of data.
- **Few deaths per training set** when censoring is high, hence the wide spread.
- **Convergence.** lifelines reports that some of the overfitted fits did not fully
  converge. They are kept, and counted as `unconverged_fits`.
- **No countermeasure is evaluated yet.** Publishing the baseline curve on a coarse grid
  removes the exact dates used by B; its cost will be measured in M4.
