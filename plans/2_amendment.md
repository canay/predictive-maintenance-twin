# Amendment to the second plan

Fixed on 2026-12-29 12:14 (UTC+3), before the runs that it plans. The plans use the names of their time: the original evaluator or rule is the renewal rule, and the corrected one is the mode-aware rule. Statements about people and tools were left out or put in general terms for the archive.

## 1. What was known when this text was written

- The confirmatory result of V2: none of the 12 combinations passes; a separately written program reproduced all 11,700 selections and costs of the 300 replicates without a difference
  (`results/confirmatory.json`, `results/recompute.json`).
- The first closed loop (Amendment 1 of V1, item N9): policies of V1, one product type per machine for the whole run, no run-in. It lies 1.3% to 1.9% below the renewal rule for all policies. An AI system that was
  asked about it named candidates for this gap (type weighting, start with new tools, shared noise, persistent air temperature) and asked for policies and
  controls chosen with the renewal rule, a run-in, and an exact benchmark.
- Item E2 below has been computed. It uses no simulated data.

## 2. Items

E1. Running machines (`src/running.py`). For each of the 200 V2 replicates: 40 machines, 150 cycles of run-in, 500 counted cycles, seeds 2724000000 + r, models of the replicate. Every new tool gets a product
type at random, as every episode does. Policies chosen with the renewal rule on the validation pool of the replicate: ungated, fine, gates, matched thresholds, wear gates, wear limits, age limit; the ungated
policy and the gates chosen with the mode-aware rule; the replacement ages of least cost from E2. Two oracles that no gate can be: one acts like the ungated policy but never before a shock (ten thresholds; the threshold is chosen on
one half of the replicates and scored on the other), one acts one cycle before every failure by wear. Two versions: a new tool after every failure; the tool stays after HDF, PWF, and RNF. Reading: a gate counts as better only if the
95% intervals against the matched threshold and against the wear gate both lie above zero. No test.

E2. Exact long-run cost (`src/exact.py`). Loads are independent draws from the AI4I records, so the life distribution of a tool and the long-run cost of any replacement age follow from the failure rules without
simulation, and so does the expected value of the mode-aware rule. Given type and survival only the age of a tool carries information about the coming failure. A replacement age per type is therefore the best policy without knowledge of
the future, and its cost is a floor for every gate.

E3. Levels. The chosen single wear limit has an exact cost. For each replicate the cost of a policy is taken as its difference from this wear limit in the same pool (or on the same machines) plus the exact cost. The accounting rules are compared
with the running machines in this way.

E4. Outcomes of the V2 policies under the renewal rule: replacements, failures by wear, other failures, and cycles; early burden with cutoffs 5, 10, 15, 20, 30 and share of actions with a longer lead or before another failure with
cutoffs 10, 20, 30, 40; per operating cycle of the policy, per cycle of a common exposure, per action, and for wear-related endings only. Descriptive.

E5. Imperfect replacement, selection repeated with every assumption: a replacement leaves the old tool in place with probability 0.25 or 0.50, and the failure of the old tool follows (cost p + k, T cycles); or a replacement needs a notice of 2 or 5 cycles, the tool stays in use,
and a failure in the meantime costs k and cancels it. These replace the prevention probabilities by failure mode of V1, which belong to the mode-aware rule.

E6. Equal numbers of different policies (item N3 of Amendment 1 to V1) under the renewal rule.

E7. The reweighting of episodes to other shares of failure modes is dropped. It treats a coming shock as a property of the tool. The two scenarios with fewer shocks and the exact costs for any share of shocks replace it.

## 3. What each outcome of E1 means

| Outcome | Consequence |
|---|---|
| No gate better in either version | The article says so for the renewal rule and for running machines. |
| A gate better in one version | It is reported with size and version; the statement on gates is limited accordingly. |
| Running machines and renewal rule differ by more than 1% for the policies of a kind | The comparison of policies rests on the running machines, and the difference is explained or named as open. |
