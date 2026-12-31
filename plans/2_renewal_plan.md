# Second analysis plan: renewal plan

Fixed on 2026-12-29 08:58 (UTC+3), before the runs that it plans. The plans use the names of their time: the original evaluator or rule is the renewal rule, and the corrected one is the mode-aware rule. Statements about people and tools were left out or put in general terms for the archive.

## 1. Why a second version

The accounting rule that r0 and V1 call "corrected" is biased. It follows a machine beyond a replacement only when the next
failure is a shock (HDF, PWF, RNF) and closes the account at the replacement when the old tool would have failed by wear first. The rule that
r0 calls "original" closes every account at the tool change. In this simulator loads are drawn anew in every cycle and shocks do not depend on
the tool, so a tool change is a renewal, and that rule is the renewal-reward estimate of the long-run cost per cycle.

Evidence known before this text: running machines without learned models against both rules
(`results/rule_audit.json` of the rule audit), the first 8 replicates of the closed loop of
Amendment 1, item N9, and the answer of an AI system that was asked to test the renewal argument and found it correct.
Also known: the 200 stored replicates of V1 selected and scored again with the renewal rule (`results/renewal.json`): no gate is cheaper than both controls
in any of the 12 combinations.

Names from here on: renewal rule (the original rule) and mode-aware rule (the attempted correction).

## 2. Confirmatory analysis

- Data: 200 new replicates of the main scenario, seeds base 2720000000 with the offsets of V1. Program: `run_r1.replicate` of V1, unchanged.
- Selection and scoring: renewal rule. A replaced tool costs p and has a + 1 cycles, a failed tool costs k and has T cycles. All other rules of V1 stay: candidates, tie rules,
  matched threshold, wear gate, pool sizes, cost ratios 5, 10, 20.
- Test: that of V1, item A4. For each of the 12 combinations of gate family and ratio, one-sided sign-flip tests (99,999 draws) against the matched
  threshold and the wear gate; the larger p-value counts; Holm over 12 at 0.05.
- This is the main comparison of the article. The planned comparison of V1 is reported as made with the biased rule.

## 3. Further analyses (descriptive)

- Two scenarios of V1 with their retention probabilities, 50 new replicates each, same selection and scoring.
- Ungated policy, fine threshold, shuffled gates (between cycles, between machines), wear limits, age limit, and perfect timing as in Amendment 1. The policy that knows the failure mode knows future
  shocks and cannot be scored on separate episodes; it is only scored in the closed loop.
- Two by two: policies selected by either rule, scored by either rule, on the V1 pools and the new replicates.
- Closed loop of Amendment 1, item N9, as planned there (100 replicates), as the judge between the two rules. It continues after a stop at 16 replicates; the stop had no relation to its results for the gates.
- Better models of Amendment 1, item N10, with the renewal rule, new seeds (base 2730000000), 100 replicates; repetition rule as before.
- The seeded-fault experiments stay as they are. The first of the five evaluators implements the mode-aware rule as its specification. Its faults are deviations from that
  specification; the experiment says nothing about whether the specification is right.

## 4. What each outcome means

| Outcome | Consequence |
|---|---|
| No combination passes | The article says that no gate was cheaper than both controls, now under a rule that agrees with running machines. |
| A combination passes | It is reported with size and scope and becomes part of the main message. |
| The closed loop agrees with the renewal rule | The article withdraws the statement that this rule was an error and presents the correction as the accounting error of the case study. |
| The closed loop agrees with neither | Both rules are reported with their distance to it, and the comparison of policies rests on the closed loop. |

## 5. Conduct

Every runner checks the lock. At most four processes. Nothing is added to Section 2 after the first replicate.
