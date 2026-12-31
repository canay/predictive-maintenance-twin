# Amendment to the first plan

Fixed on 2026-12-29 08:12 (UTC+3), before the runs that it plans. The plans use the names of their time: the original evaluator or rule is the renewal rule, and the corrected one is the mode-aware rule. Statements about people and tools were left out or put in general terms for the archive.

## 1. Status

- Written after all results of protocol V1 were known. V1 stays unchanged: its confirmatory analysis A4, its rule E7 for the
  first five evaluators, and every number computed under it. No item below can turn a verdict of V1.
- Section 12 of V1 says that nothing is added after results are seen. The items below are therefore reported as additions
  made after the main results were known, never as part of the plan of V1.
- Items on stored replicates (N1 to N6) describe. Items that could be fitted to known results (N8 to N10, N12, N13) use new
  random numbers or new programs.
- Every item is reported, whatever its outcome.
- Seen before this text was written: a first computation of N1 at 07:59 (veto oracle 0.33%, 0.18%, 0.10% below the ungated
  policy at ratios 5, 10, 20 in the main scenario). Nothing else.

Common definitions: cost ratios 5, 10, 20; corrected rule; percent = (control - policy) / control, so positive values favor
the policy named second; 95% percentile bootstrap intervals over replicates (10,000 draws, seed 271001).

## 2. Stored replicates (scenario 0: 200, scenarios 1 and 2: 30 each)

**N1. Ceiling of any gate.** Three policies with knowledge that no gate has. (a) Veto: the ungated policy acts only in
episodes that end by TWF or OSF. (b) Latest trigger: in these episodes the action comes at the last preterminal cycle with a
predicted life of at most h. (c) Perfect timing: one action at the last preterminal cycle of every episode that ends by TWF
or OSF. For (a) and (b) h is chosen on the validation pool among the ten thresholds. Reported against the ungated policy and
the 60-candidate wear gate.

**N2. Classical rules without a learned model.** (a) Wear limit: act at the first preterminal cycle with tool wear of at
least w, w = 100, 105, ..., 240 min or never. (b) Age limit: act at the first preterminal cycle number of at least a,
a = 5, 6, ..., 120 or never. (c) Wear limit per machine type: three limits from the grid of (a), found by coordinate search
from the common limit until nothing improves. Selection by the lowest corrected validation cost; ties go to the higher
limit. Reported against the ungated policy, the gates, and the wear gates.

**N3. Equal number of different policies.** For every replicate, ratio, and family the distinct validation action rows of the
gate candidates (n_g) and of the wear-gate candidates (n_w) are counted. Two hundred random subsets of size min(n_g, n_w) are
drawn from the distinct rows of each side (seed 2712800000 + replicate). The best row of each subset is chosen on validation
with the tie rules of V1 and scored on evaluation; costs are averaged over the subsets. The same is done for gate against
ungated threshold with min(n_g, n_u).

**N4. Life error where decisions are made.** Root-mean-square and mean error of the predicted life on evaluation cycles with
a predicted life of at most 40 and of at most 10, in episodes that end by TWF or OSF, where the true remaining life is known.
By scenario. Reason: the error of 6.5 cycles in V1 comes from separate pools without other failure modes and cannot depend on
the mix.

**N5. Weights for all five modes.** Episodes are reweighted so that the shares of TWF, OSF, HDF, PWF, and RNF endings equal
the shares of the 373 AI4I labels (46, 98, 115, 95, 19). Policies stay unchanged. Reported next to the two-group weights of V1,
which keep the simulated proportion of TWF to OSF.

**N6. Shuffled gates that keep more structure.** (a) The cycle-wise shuffle of V1 at the setting of the gate, without a new
selection. (b) An episode-wise shuffle: the sequence of gate decisions of an episode is replaced by that of another episode
of the same machine type, aligned by the order of the candidate cycles (the last decision is repeated when the donor is
shorter); donors come from a random cyclic order within the type (seed 2712900000 + replicate). With a new selection and at the
setting of the gate.

## 3. Models

**N7. Forests of the gates.** Forests with the settings of V1 (100 trees, leaf size 2, balanced weights) in five stratified
80/20 splits of AI4I (seeds 0 to 4): area under the receiver operating curve, average precision, precision, recall, and F1 at
thresholds 0.1 to 0.9, recall by failure mode at 0.5. The same for the target "TWF or OSF".

**N8. Tuning.** On data used nowhere else (base 2709000000). Life model: the setting of V1 and 40 random settings (learning
rate 0.01 to 0.2, 100 to 800 iterations, 7 to 63 leaves, minimum leaf 20 to 200, L2 penalty 0 to 10; seed 2709), mean
root-mean-square error over five pairs of training (400 episodes) and test pools (200 episodes) without shocks; the lowest
error wins. Lower bound: the error of the best prediction from machine type and wear, from 200,000 simulated episodes.
Forests: leaf size (1, 2, 5, 10, 20) x features per split (square root, all) x class weights (none, balanced), chosen by the
mean average precision in five stratified splits of AI4I for the targets "any failure" and "TWF or OSF"; for the forecast
forest of N10 leaf sizes 5, 20, 50, 100, 200 and the mean log loss over five pairs of history pools.

## 4. New simulations

**N9. Closed loop without a prevention rule.** For replicates 0 to 99 of scenario 0 the models are trained again from their
seeds and the stored selections are used. New machines (seed 2712000000 + replicate): 24 of type L, 12 of type M, 4 of type
H, 500 cycles each, with common random numbers for all policies. A replacement sets tool wear to zero and draws a new wear
limit; nothing is credited. The failure rules of the simulator decide what happens afterwards. A policy may act any number of
times. Two versions: (A) every failure is followed by a new tool; (B) the tool stays in place after HDF, PWF, and RNF. Cost per
cycle is the total cost over the same 500 cycles for every policy. Policies: ungated, fine threshold, gates, matched
thresholds, wear gates, the rules of N2, and the ungated policy and gates chosen with the original rule. Reported: cost per
cycle next to the values that the original and the corrected rule give for the same policies on the stored evaluation pools
(type-weighted), all differences of V1, and replacements and failures per 1,000 cycles.

**N10. Better models for the gates.** One hundred new replicates of the main scenario (base 2710000000, offsets of V1; history
training pools base + 5000 + r). All policies use the tuned life model of N8. Four sets of three forests with 100 trees supply
the gates: F0 the setting of V1; F1 any failure, tuned; F2 "TWF or OSF" on AI4I, tuned; F3 forecast of the cause, trained on
400 simulated histories with all modes, cycles with a predicted life of at most 40, target "the episode ends by TWF or OSF",
tuned. Per set the four gate families of V1 (31 configurations) and a fifth without an explanation: the mean forest
probability is at least one of its nine deciles among the validation candidate cycles at that h. Selection, matched
threshold, and wear gate as in V1, the wear gate with as many quantiles as the family has configurations. Reported: the 60
combinations of set, family, and ratio against both controls. A combination whose two intervals lie above zero is repeated on
100 further replicates (r = 100 to 199), and only the second result counts for it.

## 5. Seeded faults

**N11. Expected values on random cases (first five evaluators).** For the 178 relevant accounting faults of V1: random
single-episode cases of the study generator with the expected totals of the correct program, as many as the mechanism check
has runs in that system, 200 repetitions. Reported: median and range of the share of faults found, next to the 159 found by
the hand-scored cases and the 25 found by established tests. Question: do the expected values or the choice of the cases find
the faults?

**N12. Improved checks on three new evaluators.** Specification: `SPEC.md` of the second seeded-fault series
(cold standby with one workshop place; imperfect repair with overhauls; group replacement). The programs are written by a
second programmer (named in Section 3.8.6 of the article) from that text, without knowledge of the checks. Before the freeze they have to agree with
separate programs, written from the same text by the author of the checks, on 10,000 random inputs; a disagreement is settled
by the words of the text and recorded.
- Parts: accounting and acceptance (with the predictor of the third system). The statistical part is not repeated.
- Faults, relevance (10 of 200 studies), and the unresolved class as in V1.
- Procedures: E, established tests of V1; E+, the same and random cases with expected values; C1, the first version of the
  checks applied by the rule of V1 (single event, every event type, action or none, lead 0, 1, long; perfect and constant
  predictor; relabeling); C2, the improved checks. C2 adds cases with at least three renewals per unit, two episodes in
  one call, and events exactly at an age limit, a visit, or the horizon, and it adds values on both sides of and at every
  acceptance limit. E and E+ get the same number of executions as C2.
- Valid evaluators: 40 per system (four code forms, ten parameter records).
- Reading rule, fixed here: that of E7 for C2 in the three new systems. The first result of V1 stays in the article.
- Order: programs, checks, freeze by hash, faults, scoring. Nothing is edited after the freeze. Root seed 2711000000.

**N13. Graded faults for the control check.** Mechanical faults left only one relevant case in V1. For the four control
programs of V1 the share of scores that the shuffle leaves in place is set to 0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, and 1, and the
shuffle is limited to blocks of 2, 4, 8, and 16 neighbors. First version of the check: 40 constructions, fewer than 30 moves
fail. Improved version: 200 constructions, fewer than 190 moves fail (expected 196). Two hundred runs per grade (seed
2711500000). Reported: share of runs that fail and the lost part of the difference between treatment and control. No
"supported" verdict is possible, because E7 asks for mechanical faults.

## 6. Study 2

**N14. Counts.** Exact zeros, differences at rounding level, and the number of planned differences that miss the precision
criterion with the critical values 130.80 and 3.09, from the stored results. Study 2 stays closed.

## 7. What each outcome means for the text

| Outcome | Consequence |
|---|---|
| N1 veto below the wear gate | The text says that knowledge of the cause could save at most this much, so no better explanation of the cause can change the verdict; what remains is timing. |
| N2 a rule without a learned model is cheaper than the policies with one | The text says so in the main results. |
| N3 a deficit disappears | The statement about that control is narrowed to the matched threshold. |
| N4 the error grows with the mix | The sentence about the unchanged error is replaced by the measured values. |
| N6 a gate beats a shuffle that keeps its time structure | The text says that the content of this gate has an effect. |
| N9 agrees with the corrected rule | The corrected rule is described as confirmed by a simulation without a prevention rule; the open assumption is that a new tool resets the wear and nothing else. |
| N9 disagrees | Both results go into the main text, and the verdict is limited to the accounting model. |
| N10 a combination survives the repetition | It is reported as an exploratory improvement. |
| N10 none survives | The text says that tuned and better aimed models did not change the result. |
| N12 C2 meets the rule | The check is described as supported in new programs after improvement; the first result stays next to it. |
| N12 C2 misses the rule | It stays a candidate. |
| N11 or N12 random cases with expected values find as much | The text says that the expected values and not the design of the cases find the faults. |

## 8. Conduct

- Every runner verifies the lock of this file and stops on a mismatch. Smoke runs use seeds + 9000 and are not reported.
- Host: this computer, at most four processes at below-normal priority.
- The numbers that enter the article from N1 to N3, N5, N6, and N9 are computed a second time by a program that does not
  import the first one.
- If a run of N9 or N10 takes longer than four hours in total, it stops at the replicates that are complete, in the order of
  their numbers, and the number is reported.
