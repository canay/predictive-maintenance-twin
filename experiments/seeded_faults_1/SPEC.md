# Specification of the five evaluators and of the scoring (protocol items E1 to E7)

Date/time: 2026-12-29 02:45 +03:00

Written before any fault was generated. Every system has its own code in `src/systems.py`; no stage code is shared.
Parameter ranges are those of the function `params`. Pools per study: 30 (S1, S2, S5) or 40 (S3, S4).

## Accounting rules

- **S1 tool replacement (derivation).** An episode has length T and a terminal mode. An action at cycle a counts only if
  a < T - 1. A counted action on modes 0 and 1 prevents the failure and ends the episode after a + 1 cycles. On modes 2 to
  4 the failure and all T cycles stay. Cost: cp per action, cf per failure, cd per downtime cycle (dp per action, dc per
  failure).
- **S2 k-out-of-n repair (derivation).** A repaired component has failure probability 0. The system is down when fewer than
  k components work. Cost: cr per repair, cs once per episode with a repair, cf times the down probability.
- **S3 age replacement with minimal repair (transfer).** Replacement at every multiple of the policy age before the
  horizon H. Wear-out failures belong to one renewal cycle and count up to and including min(age, time left). Shock
  failures count up to H whatever the policy does. Every failure is minimally repaired. Cost: cr + cd dr per replacement,
  cm + cd dm per failure.
- **S4 gamma deterioration with imperfect inspection (transfer).** Inspection every tau cycles. A level at or above L is a
  hidden failure. Every hidden cycle costs cd when it is spent, also when a shock or the end of the trace comes before
  the next inspection. At an inspection a hidden failure is repaired (cc) and counted; otherwise a measured level at or
  above M triggers preventive replacement (cp). Both end the episode. A shock ends the episode at once, costs cc, counts
  as a failure and precedes the hidden cost and the inspection of the same cycle. Every inspection costs ci.
- **S5 two-unit opportunistic replacement (transfer).** At a failure the failed unit is replaced (set-up cs, unit cu, failure
  cf). If both units fail at the same moment, both are replaced in one visit: one set-up, two units, two failures.
  Otherwise, if the other unit has reached age theta, it is replaced in the same visit for cu only. Events after H do not
  count. A trace with too few lives raises an error at the moment the missing life is needed.

## Applicability matrix

| Stage | S1 | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|
| Accounting | yes | yes | yes | yes | yes |
| Control construction | yes | yes | no | yes | yes |
| Acceptance gates | yes | yes | yes | yes | yes |
| Inference | yes | yes | yes | yes | yes |

S3 compares two fixed ages; no score selects an action, so a shuffled control has no object there.

## Other stages

- **Control.** The scores of the eligible opportunities are randomly permuted among them, then the rule of the treatment
  arm is applied: S1 best one; S2 best two, best first; S4 the first at or above 0.7 and the best one; S5 all at or above
  0.7. If no score reaches 0.7, S4 and S5 take the best one, in the control and in the treatment arm.
- **Acceptance.** S1 range-normalized root-mean-square error and R2; S2 the same and the overlap of the top two, where cases
  tied with the second place belong to the top; S3 mean and largest relative error of the single cases and R2; S4
  range-normalized error, range-normalized bias and rate of wrong threshold decisions; S5 Brier score, skill and
  calibration drift. A value equal to its threshold is accepted. S2 and S5 also contain a predictor that must not depend
  on the order of the components.
- **Inference at level 0.05.** S1 sign-flip test; S2 studentized bootstrap maximum over three contrasts; S3 Student t interval;
  S4 bootstrap t; S5 sign-flip maximum over three contrasts.

## Study decisions

Accounting and inference: signs of the mean contrasts and rejections. Control: sign and rejection of treatment minus
control. Acceptance: all gate results for three surrogates and twenty threshold decisions of the predictor.

## Valid evaluators (Set V)

Four code forms times ten parameter records per system (`setting`, records 0 to 9; the reference and the faulty evaluators
use record 10). The record includes the number of resamples. Both procedures receive the record of the evaluator. The forms
are valid for these reasons: the accounts are additive over episodes, so reversed order, two halves and single-episode
sums give the same totals; three other algorithms for a uniform permutation (sorted uniforms, Fisher-Yates, reversed
permutation) give the same control distribution; the acceptance metrics do not depend on the order of the cases
(reversed, sorted by target, shuffled); the tests keep their level under another random seed, reversed pools and a common
rescaling of the contrasts.

## Scoring

- Every system, purpose, parameter record and repetition has its own random stream (`stream`).
- The negation of a condition that consists of one comparison equals the negated relational operator. It is generated once.
- P0: a mutant that raises an error in one of the 200 study configurations, returns no finite rate or no valid choice, or
  needs more than 300 s for them. The stage code has no open loop, so a single call cannot hang. Errors of the scoring
  program itself are never counted; they stop it.
- Every other mutant is compared with the reference on 10,000 random inputs. Without any difference it is unresolved and
  leaves the counts. Otherwise it is relevant if at least 10 of the 200 study decisions change.
- An error inside a check or test counts as a detection by that procedure and does not shorten its remaining executions.
- Established testing of the accounts: finite and non-negative output, episode order, cost scaling, duplication, an
  all-pass gate against the ungated policy, monotonicity in the failure cost. Of the control: eligibility, number of
  choices, equal scores, one eligible opportunity, reproducibility. Of the gates: values 2% inside, 2% outside (for the two
  counting gates the next attainable values) and exactly at every threshold. Of the inference: 200 null runs, the first with all contrasts zero (A/A), and 200 planted effects.
- The control check adds 40 natural decisions for its warning. Established testing gets the same number of executions.
- The warnings of the degeneracy check describe the data of a study. The tolerance warning needs two gates that bound the
  root-mean-square error; S1, S2 and S5 have them. Warnings are reported and never counted.
- Set D illustrates the 24 faults of protocol Appendix 1. Faults 13, 16, 17 and 19 leave the code correct and change
  thresholds or data.
