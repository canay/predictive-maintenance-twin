# First analysis plan: mode-aware plan and first seeded-fault series

Fixed on 2026-12-29 01:51 (UTC+3), before the first replicate and the first seeded fault. The plans use the names of their time: the original evaluator or rule is the renewal rule, and the corrected one is the mode-aware rule. In this plan, r0 is the experiment with the 15 shared evaluation pools, CAL1 is the multi-component repair experiment, and scalar means a threshold policy without a gate. Item labels such as A4 are used in the program comments. Section 10 and item J1, which concern the text of the article and this archive, were left out.

## 1. Questions

1. Does an attribution gate lower the corrected cost rate against validation-frozen controls that use no attribution
   and have the same action count or the same search budget, when training, selection and evaluation are repeated?
2. How far did the evaluator defect reach into the validation selection?
3. How do failure-mode mix, tool-wear exposure and prevention assumptions move the result?
4. Do the four proposed checks detect faults they were not derived from, at what false-alarm rate, and what do they
   add to established testing?
5. Under which analytical condition does the prevention-credit rule reverse a cost direction?

## 2. Known before the lock

- All results of the submitted version r0.
- The stored selections and action counts: ungated thresholds 12 to 20, signed-gate threshold 8, matched scalar
  thresholds 4 to 6; about 57 signed-gate actions and 89 to 93 ungated actions per 400 episodes.
- The validation selection of r0 used the original evaluator, which credits replacement for every terminal mode.
- The closed-form reversal condition of item F1 reproduces all 11,880 reversals over the 51,030 published grid cells
  with no value mismatch.

Not computed: any selection under the corrected evaluator, any new comparator, any new pool, any fault injection.

## 3. Evaluator semantics

Intervention: tool replacement. Affectable modes: TWF and OSF, because both depend on accumulated wear that the
replacement resets. Unaffected modes: HDF, PWF and RNF, because their rules contain no wear term. The label field
`modes` survives into every reducer, and every run writes action, failure, cost and credited-prevention counts per
mode. Credit for a mode whose prevention probability is zero in the scenario at hand stops the run. Costs, downtimes
and ratios are those of r0 (c_p = 1, c_d = 0.05, d_p = 2, d_c = 10; ratios 5, 10 and 20).

## 4. Comparator and selection analysis

**A1. Propagation on the stored pools (descriptive).** The r0 selector is replayed twice on the five stored validation
pools, once with the original and once with the corrected accounting. Nothing else changes: same candidates and same
secondary keys (scalar: cost, then h; gate: cost, then the r0 excess measure, then h, then configuration name). Both
selections are scored with the corrected evaluator on the 15 stored evaluation pools. Reported: selected settings,
action counts, mean cost rates and the number of cost directions that differ. No test is run on these pools. The r0
decision stays in the record as the decision of the r0 rule. The same replay is repeated inside the replicates of A2,
again as a description only.

**A2. Nested replicates (primary data).** Two hundred independent replicates r = 0..199. Each replicate trains its own
RUL model (400 degradation-only episodes), fits its own three 100-tree any-failure forests on all AI4I rows, selects on
its own validation pool (300 episodes, corrected evaluator) and is scored on its own evaluation pool (400 episodes).
Model settings are those of r0. Seeds for scenario s: base = 2612280000 + 10000 s; training base + 1000 + r, validation
base + 2000 + r, evaluation base + 3000 + r, forests base + 4000 + 3r + {0, 1, 2}, permutations base + 6000 + r, RUL
test pools base + 7000 + r (200 degradation-only episodes, used only for the reported RUL error); the RUL model has
random state r. The
replicate is the unit of analysis, so its spread contains training, selection and evaluation variability. All results
are conditional on the AI4I table and the simulator rules.

**A3. Controls, all frozen on the validation pool of the same replicate.**

| Name | Definition | Candidates |
|---|---|---|
| Ungated | r0 scalar grid | 10 |
| Fine scalar | never act, or h = 0..60 | 62 |
| Matched scalar | the fine-scalar member whose validation action count is nearest to that of the selected gate; ties by lower corrected validation cost, then lower h | tied to the gate |
| Raw-wear gate | RUL trigger at one of the ten r0 thresholds, and tool wear at or above the j/(K+1) quantile (j = 1..K, linear interpolation) of wear among the preterminal validation cycles that meet this trigger; without such cycles the candidate never acts; K is the number of configurations of the compared family (1, 6, 9, 15) | same as the family |
| Permuted gate | all masks of a pool moved by one common permutation inside strata of preterminal candidate cycles; a stratum holds the cycles with the same smallest r0 threshold they meet; separate permutations for validation and evaluation; then selected like the gate | same as the family |

Selection order everywhere in A2: corrected cost rate, B15, h, configuration name. Nothing is matched again on
evaluation data and no evaluation is left out. Reported for every grid: the number of distinct first-action vectors, as
its effective size. Reported for the matched scalar: signed and absolute action-count gaps on both pools and its cost
penalty against the fine scalar. Reported for the permuted gate: the share of episodes in which it acts at another
cycle than the original gate.

**A4. Primary test.** For each of the 12 family and ratio cells the question is whether the gate has a lower expected
corrected cost rate than both the matched scalar and the raw-wear gate. With d_r = cost rate of the control minus cost
rate of the gate in replicate r, each comparison uses a one-sided sign-flip test on the mean of d_r (99,999 random sign
vectors, ties counted, plus-one correction, seed 2612287001), because the claim is directional. The test is used as a
large-sample test; exact sign symmetry is not assumed. The cell p-value is the larger of the two; Holm correction runs
over the 12 cells at 0.05. This is the only confirmatory analysis. A pass supports the sentence "lower corrected cost than
both named controls in this simulator" and nothing about attribution content. Reported with it: the mean difference, the
mean difference in percent of the mean control cost, their 95% percentile bootstrap intervals over replicates (10,000
resamples, seed 2612287002), the standardized paired effect with its interval, and the number of replicates in which
ratios 10 and 20 select the same settings.

Orientation, not a power claim: in r0 the pool-level relative contrasts, each averaged over five selections, have
standard deviations of 0.45% to 0.71% against the matched control and 0.59% to 1.52% against the ungated control. A
single replicate will spread more. With 1% to 3%, 200 replicates resolve about 0.25% to 0.74% at the first Holm step.

**A5. Attribution content and secondary outcomes (intervals, no p-values).** The cost difference between the gate and the
permuted gate shows whether the content of the mask matters beyond its pass rate and its search budget. B15, FA30,
action counts, failures and availability are given for the gate and all controls.

## 5. Simulator and mechanism analyses

**B1. Why the mixes differ.** Per-cycle failure frequency of each mode by tool-wear band, in the AI4I rows and in the
stored calibration cycles, and the episode share these frequencies imply under first-failure stopping.

**B2. Mode-mix and tool-wear scenarios.** Two views are kept apart. Composition only: the mode-specific cost and cycle
totals of the fixed A2 policies are reweighted to TWF+OSF shares of 0.35, 0.386 and 0.50, with the proportions inside
each group unchanged. Composition and exposure together: HDF, PWF and RNF events are kept with probability q. Every
potential event has one uniform draw fixed by pool, episode and cycle, so all bisection steps share their trajectories.
q is set on ten calibration pools of 600 episodes (seeds base + 5000..5009) to give a share of 0.386 (scenario 1) or
0.50 (scenario 2), each within 0.01; no policy outcome is looked at during this step. Then 30 nested replicates per
scenario follow A2 and A3. Reported: tool-wear mean and KS distance to AI4I, RUL error, gate pass rate, action counts,
and the contrasts of A4 with intervals and without tests. Both views are post hoc sensitivity analyses.

**B3. Prevention assumptions.** The A2 policies are scored again as expected total cost divided by expected total cycles.
Every action is charged, and an unsuccessful prevention restores the failure and the full exposure. Prevention
probability is 1, 0.75 or 0.5 for TWF and OSF and 0, 0.1 or 0.25 for HDF, PWF and RNF (nine cells); two more cells keep
the baseline probabilities and require a lead of at least 2 or 5 cycles for TWF and OSF. Each cell is reported for the
frozen policies and for policies selected again under the same assumption.

**B4. Calibration window.** All five rate ratios are reported against the 0.20 to 5.00 window, which is described as a
sanity bound and not as a calibration target; B2 carries the sensitivity.

## 6. Outcome definitions

**C1. Thresholds.** Burden beyond 5, 10, 15, 20 and 30 cycles; false actions beyond 10, 20, 30 and 40 cycles.

**C2. Exposure.** Each burden is divided by the policy's own cycles, by the no-intervention cycles of the same pool (one
common reference for all policies), and by the number of actions.

**C3. Modes.** Each burden is computed over all modes and over TWF and OSF only; wasted actions on unaffected modes are
counted separately.

Reported for C1 to C3: in how many of the 12 cells the gate burden exceeds each primary control, for every variant.

## 7. Model roles

**D1.** Per-mode random forests on the five r0 splits: precision, recall and F1 at thresholds 0.05, 0.10, 0.20, 0.30 and
0.50 and at the threshold that maximizes F1 on out-of-bag training predictions, with the number of test positives. These
forests never gate an action; the table goes to the supplement.

**D2.** A trace of model roles: the RUL regressor triggers, the three any-failure forests supply the attributions, the
per-mode forests serve the fidelity audit only, and the 300-tree risk forest serves the legacy risk policy only.

## 8. Fault-injection experiment

**E1. Systems and applicability.** Five small evaluators with four stages: accounting, control construction, acceptance
gates, inference. S1 tool replacement and S2 k-out-of-n repair resemble the studies the checks came from and are
reported apart. S3 age replacement with minimal repair, S4 gamma deterioration with imperfect inspection, and S5
two-unit opportunistic replacement with a shared set-up cost are the transfer systems. Each system has its own written
specification and its own code for every stage its study type needs. An applicability matrix marks the stages a system
does not have. Code shared by systems is mutated and counted once.

**E2. Order.** First the specifications, reference evaluators, valid variants with a written justification and the
applicability matrix; then the checks and baseline tests; then a hash freeze; then fault generation; then scoring.
Nothing is edited after the freeze.

**E3. Fault sets.** Set M (primary): mechanical first-order mutants at every site of the applicable stages. The
replacements are fixed: + with -, * with /; each relational operator by its boundary neighbour and by its negation; a
numeric constant c by c + 1, c - 1 and 0 (1 when c is 0); a condition by its negation; a single assignment removed. Above
400 mutants per system a sample stratified by stage is used (seed 2612288001). Mutants that raise an error or time out are
reported under P0. Mutants that agree with the reference on 10,000 random inputs are called unresolved, are reported, and
leave the sensitivity counts. Set D: the 24 domain faults of Appendix 1, as illustration only. Set V (false alarms): 40
valid evaluators per system, four code forms times ten parameter settings.

**E4. Claim relevance.** For each system 200 study configurations are drawn from a frozen distribution with a seed used
nowhere else. Mutant and reference run on the same random numbers. A mutant is relevant when the study decision (sign of
the policy contrast, acceptance, or inference decision) differs in at least 10 of the 200. Outputs of checks and tests do
not enter, and their fixtures use other inputs.

**E5. Procedures compared.** P0 execution only. P1 established testing: finite and non-negative outputs, episode-order
invariance, cost scaling, duplication, equality of an all-pass gate and the ungated policy, monotonicity in the failure
cost, boundary-value tests of every acceptance threshold, known-null and known-effect runs of the inference, and an A/A
run. P2 the four checks as defined in Appendix 2. P3 both. P1 and P2 get the same number of test executions per system. A
detection counts only when the reference evaluator passes the same check.

**E6. Measures.** Counts per transfer system: relevant mutants found by P1, P2 and P3, those found by P3 and missed by
P1, the same by stage, and alarms of P1, P2 and P3 on Set V. No pooled test or interval is given, because mutants of one
system are not independent.

**E7. Reading rule.** A transfer system qualifies for a check when the stage applies and has at least 20 relevant mutants.
A check is called supported when, in at least two qualifying systems, it finds at least 80% of the relevant mutants of its
stage and raises an alarm on at most 2 of the 40 valid evaluators. With fewer than two qualifying systems the result is
"not assessable". Otherwise the check stays a candidate and its misses are described. The paper names the systems.

## 9. Analytical and supporting items

**F1.** Closed form. For policy totals C and T under the original rule, u credited actions on unaffected episodes and
l returned cycles, the corrected rate is (C + u k) / (T + l) with k = c_c + c_d d_c. A reversal occurs exactly when the
gated-minus-scalar difference changes sign between C/T and this rate.
**F2.** Threshold forms of F1 in the cost ratio, the affectable share and the lead, and one figure of the reversal region.
The published grid stays as an illustration in the supplement, with its 8,505 label-collapsed configurations and 6,781
accounting signatures, and is never read as an occurrence rate.
**F3.** Decomposition of the 24 r0 cost contrasts into u and l.
**G1.** Selected h, configuration and action counts by arm and by mode, for r0 and for A2.
**H1.** Size of the differences per 1,000 operating cycles in units of one corrective action, with failures avoided. No
threshold of practical importance is claimed.
**I1.** Replay of the 100,000 recorded CAL1 replicates; the smallest nonzero denominator per contrast and its ratio to
the full-sample standard error.

## 11. What each outcome means for the paper

| Outcome | Consequence |
|---|---|
| No cell passes A4 | The paper states that no gate lowered the corrected cost below both named controls and gives the intervals. |
| At least one cell passes A4 | The passing cells are reported with size and scope; the r0 decision is kept as the decision of the r0 rule and is no longer the headline. |
| A5 interval contains zero | The paper says that no effect of mask content was detected. |
| A1 or A2 selects other settings than r0 | All policy comparisons use the corrected selection; the r0 selection is shown as part of the defect's effect. |
| Contrasts change sign in B2 or B3 | The change goes into the main results and the abstract. |
| A check meets E7 | It is described as supported by seeded faults in the named systems. |
| A check misses E7 or is not assessable | It stays a candidate, and the abstract says so. |
| P3 finds no relevant fault that P1 misses | The paper says that the checks add no detection over established testing. |

## 12. Rules of conduct

- No replicate, scenario, comparator, threshold or fault is added after results are seen. A crashed unit is repeated with
  the same seed. The r0 evaluation pools never enter the primary test.
- Every runner verifies the protocol lock first and stops on any mismatch.
- Smoke tests use engineering seeds base + 9000 and are never reported.
- Environment: Python 3.12.12, scikit-learn 1.7.2, SHAP 0.52.0, NumPy 2.3.5, SciPy 1.18.0 (measured in the project
  environment). One thread per unit, one checkpoint per replicate, hashes for all inputs and outputs.
- Host: one desktop computer, one process with one thread.
- Order: A2, then scenario 1, then scenario 2. Units still missing when the text is written are finished later with the
  same seeds and are never replaced.
- All numbers for the paper are recomputed by a second script that imports neither the runner nor the evaluator.

## 13. What stays open after this protocol

AI4I contains no intervention outcomes, so the prevention map stays an assumption. All code comes from one author, so
separate code paths are not an external replication. Seeded faults on five small evaluators do not show how often such
faults occur in published work.

## Appendix 1. Domain faults (Set D); * = observed in r0

| Class | Faults |
|---|---|
| Accounting | 1* every mode credited; 2 one unaffected mode credited; 3 credit without shortening the cycles; 4 cycles shortened without credit; 5 action at the terminal cycle counted as prevention; 6 no downtime for a wasted action |
| Control | 7* permutation undone by its own index; 8 identity permutation from a reused seed; 9 permutation after the selection step; 10 permutation of a column the gate does not read; 11 permutation outside the candidate cycles; 12 permutation of 5% of the cycles |
| Acceptance | 13* error and R2 thresholds with different tolerances; 14* order-dependent inputs in a symmetric system; 15 target range taken from training data; 16 threshold below the noise floor; 17 threshold that a constant predictor passes; 18 one average over targets of different scale |
| Inference | 19* studentized maximum on concentrated differences; 20 cycles resampled instead of episodes; 21 no centring under the null; 22 one-sided quantile for a two-sided statement; 23 one resample index reused in all draws; 24 one pooled scale for contrasts of different size |

## Appendix 2. Definition of the four checks

A violation counts as a detection or a false alarm. A warning is reported and never counted.

- **Mechanism oracle.** Violation: any combination of terminal mode, action or no action, and lead 0, 1 or long differs
  by more than 1e-9 from the hand-scored cost, failures or cycles of the specification.
- **Control nonidentity.** The control is built with 40 seeds on a fixture with 50 eligible cycles and one maximum, where a
  random permutation moves the winner in 39.2 of 40 cases on average. Violation: fewer than 30 moves. Warning: treatment
  and control disagree in fewer than 1% of the natural decisions.
- **Threshold and symmetry.** Violations: a perfect predictor fails a gate; a constant predictor passes all gates;
  relabelling exchangeable components moves a prediction by more than 1% of the target range. Warning: the error
  tolerances implied by two gates differ by more than a factor of 2.
- **Degeneracy and resolution.** Violations: more than 17 rejections in 200 seeded nulls at the nominal 0.05 level; fewer
  than 160 detections in 200 trials of a planted effect equal to the normal-theory critical value plus 1.5 standard
  errors. Warnings: the smallest resampled standard error is below 5% of the full-sample value; the critical value is
  above three times its normal-theory counterpart.
