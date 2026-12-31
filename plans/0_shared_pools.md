# Plan of the experiment with the 15 shared evaluation pools

Fixed on 2026-08-25 19:18 (UTC+3), before the runs that it plans. The names of tools and a section on file handling were removed for the archive; the rest is unchanged. E5 is this experiment, K1 to K4 are the branches of its decision tree, and MCL is the list of changes of method of the project. The burden was later measured to the failure that would have followed.

## Scientific purpose and non-purpose

E5 tests whether the already-verified negative result for explanation-gated
maintenance decisions survives a second, structurally repaired simulator
environment. It does not tune or rescue a positive gate, establish plant
validity, or create an action layer for C-MAPSS.

The contribution under test is a falsification **protocol**: validation-only
configuration selection, scalar and action-count-matched controls, continuous
early-action burden, family-wide multiplicity control, and a result-blind
decision tree. No acronym or named framework is authorized.

## Frozen lineage and source hashes

- `code/simulator.py`:
  `6A638258691BB1CD512C0286CD03636045AB02ADF4F019C2D331F3228CEE372D`
- `code/stage2_calib.py`:
  `E3BCDD2F556DA43932409B0A1ACC7482A29581DB2D1C9AF6A813E979641A6C36`
- `data/ai4i2020.csv`:
  `1DCD9C32543BEB77921A24C18D79525E698C8B055E85B3320486B427E79F5B1F`
- E9/E10 selection implementation:
  `66E6B38F5DD6B9CFEF96AB676BFECE78E29E7DD938FD5AA08166080CC5C0084A`
- E7/E8 family implementation:
  `9D2C3007CECB975CD9B1C1E212778A61619AF46267B9C94A09A1A55069D5B934`
- Frozen E5 calibration/battery runner (implemented before any E5 simulation):
  `39341E36BB2157C2EFD3D6638649E5C532092FF7252EC9ED79E6F6FB60248450`

Pre-decision engineering amendment (2026-08-25 19:32 +03:00): the first calibration
attempt completed and hash-locked all 10 raw pools but failed before writing a
summary or decision because Python's JSON encoder rejected `numpy.bool_`.
Only the JSON type adapter was added; design, seeds, simulation, thresholds,
models and decision logic are byte-unchanged. Superseding runner SHA-256:
`E94043405C35C4733C78FD8F73F2AE2A25C15D10DBB7D7B8551C0627238C7124`.
Resume must validate and reuse the 10 existing pool checkpoints.

The published AI4I/UCI source and the current verified manuscript identify the
documented type-specific wear increments and TWF interval. The implementation
must not estimate these three repaired quantities from E5 outcomes.

## Exactly three simulator repairs

1. **Terminal cap:** failure is the scientific terminal event. A 2,000-cycle
   engineering watchdog remains only to detect implementation failure; reaching
   it yields `CENSOR` and fails calibration. There is no 400-cycle scientific
   stop.
2. **Coupled wear:** one type is sampled per episode and fixes the increment:
   L=2, M=3, H=5 min/cycle. Increment is never sampled independently.
3. **TWF support:** each episode draws `w* ~ Uniform(200,240)` min. No labeled
   positive-row min/max fitting is used.

All other components are frozen to the existing simulator: type probabilities,
AR(1) air process, joint empirical bootstrap of `(delta T, torque, rpm)`, OSF
thresholds, HDF/PWF rules, RNF Bernoulli probability, and earliest-failure rule
priority. The saved AI4I risk/gate RFs remain fixed. HGBR RUL models are
retrained only because the trajectory environment changes, using the existing
architecture and hyperparameters.

## Calibration-first gate

Calibration seeds are `250825600`--`250825609`, 600 episodes per seed (6,000
episodes total). No scientific outcome, gate-family ranking, policy cost or
headline decision is computed during calibration.

Calibration passes only if every condition below is true:

1. 6,000/6,000 episodes and all required arrays are finite and schema-valid.
2. Structural violations are exactly zero for type/increment coupling, TWF
   support, terminal first-hit logic, and the 2,000-cycle watchdog.
3. Censor fraction is exactly zero.
4. Aggregate mode counts are at least 100 each for TWF, OSF, HDF and PWF, and at
   least 10 for RNF.
5. Sampled type proportions differ from the AI4I type proportions by at most
   0.02 per type.
6. Repairs do not damage unaffected channel fit beyond the locked KS ceilings:
   air 0.089, process 0.133, rpm 0.024, torque 0.024. These are the existing
   single-pool values plus 0.02; tool wear is descriptive, not an acceptance
   target because terminal stopping changes its marginal.
7. Each failure-mode rate per 1,000 simulated cycles lies between 0.20 and 5.00
   times its AI4I row-rate reference. This broad sanity bound rejects broken
   environments; it is not a fit-optimization target.

Any failure invokes K1. There is no calibration tuning or same-design rerun.

## Confirmatory battery, conditional on calibration PASS

### Units and seeds

- RUL training seeds: `250826100`--`250826104`; for each seed, 400
  degradation-only training and 200 degradation-only test episodes.
- Validation seeds: `250826200`--`250826204`; 300 episodes each.
- Evaluation seeds: `250826300`--`250826314`; 400 episodes each.
- Five validation selections are crossed with all fifteen evaluation pools.
- Ratios: 2, 5, 10, 20; headline ratios: 5, 10, 20.

### Models and policy grid

- RUL: `HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08,
  random_state=model_seed_index)`; one model per training seed.
- Validation/evaluation pool `j` uses model index `j mod 5`.
- Scalar RUL grid for deployable selection: `h in
  {2,3,5,8,12,16,20,24,32,40}`.
- Action-count-matched diagnostic: dense integer `h=0..60`; ties break by lower
  cost and then lower h.
- Cost/downtime constants remain `cp=1`, `cd_rate=0.05`, `dp=2`, `dc=10`.
- Early-action burden is `max(exact_type_specific_cycles_to_TWF - 15, 0)` per
  operating cycle. It is not FA30.

### Gate families

The 31 pre-existing E7/E8 configurations are unchanged:

1. existing absolute-SHAP top-2, quorum 2/3;
2. signed-positive top-k, k in {1,2}, quorum 1/3--3/3;
3. positive SHAP share at 0.25/0.50/0.75, quorum 1/3--3/3;
4. wear-reset model perturbation at 0/0.01/0.025/0.05/0.10, quorum 1/3--3/3.

Each family jointly selects configuration and h on its validation pool by
minimum cost; ties break by lower continuous burden, lower h and lexical config
ID. Ungated scalar h is selected independently on the same validation pool.

### Confirmatory statistics and pass rule

For each family x headline ratio x comparator (`nested_ungated`,
`action_count_matched_scalar`) x outcome (`cost_rate`, `excess15_per_op`), first
average the five validation selections within evaluation pool. Two-sided
Wilcoxon signed-rank tests use the fifteen evaluation-pool differences. All 48
tests form one Holm family at alpha 0.05.

A family passes a headline ratio only if its mean cost is lower than both
comparators, its mean continuous burden is no higher than both, and both cost
contrasts have Holm-adjusted p<0.05. A family passes E5 only if the same family
passes at least two of ratios 5/10/20.

## Locked decision tree

- **K1 calibration fail:** E5 not established; stop with one-environment D0
  paper. No retry/tuning.
- **K2 zero passing families:** negative audit-protocol transportability is
  supported across two synthetic decision environments; do not claim plant
  generalization.
- **K3 at least one passing family:** gate efficacy is environment-specific and
  the protocol detected the dependence; the old positive program remains dead.
- **K4 one-shot:** one confirmatory battery only. Any later repeat needs a new
  preregistration/MCL and preserves this run.

