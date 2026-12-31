# Plan of the test of a published evaluator of another group

Fixed on 2026-12-30 19:32 (UTC+3), before the runs that it plans. Statements about people and tools were left out or put in general terms for the archive.

## 1. Purpose and what is known before the run

The article recommends that an accounting rule is validated on a system that runs on. So far this was done for evaluators of the author only. This experiment applies the first two steps of the workflow of Section 5.1 to one published evaluator of another group.

The program was chosen from its abstract and its README, before its code was read: it is public and complete, scores maintenance policies by the long-run cost per unit of time from run-to-failure data, and comes from a group without a link to this study. It was the first program found that met these conditions; no other one was tried.

After the choice and before this plan, the article and the complete program were read. Two things are therefore known in advance.

- For the replacement decision the program divides by the time to the replacement or failure, whichever comes first. On a machine that runs on, this is the length of the cycle, so both accounts must agree.
- For the ordering decision the program divides by the time to failure. If a component fails before its spare arrives, the machine stands still for a waiting time W, which is charged as cost. On the calendar the cycle lasts until the spare arrives. The cost rate of the program divided by that per unit of calendar time is therefore 1 + E[W]/E[T], with T the life. The two
  rates agree within 1% if the mean wait is at most 2.25 time units. A policy that never orders before the failure waits about 16.

The run confirms these two statements with an independent record, measures the size of the difference for the policies of the article, and shows whether a comparison of policies depends on it. These three points are not known in advance.

## 2. Object

D. Koutas and D. Straub, "Leaf It to Renewal: Improved Predictive Maintenance Policies via Renewal Theory and Decision Trees", International Journal of Prognostics and Health Management 17(2), 2026, doi 10.36001/ijphm.2026.v17i2.5033.
Program: github.com/Dakout/leaf_it_to_renewal, commit 6101479d16121a85d23d202881aed8773f63df1e, MIT licence, used without any change. Two imports (h5py, pathos) serve storage and parallel runs only; empty stand-ins outside its folder replace them and stop the run if they are used.

Calls: `ReplacementAgent.eval_rh` with "rh1", with "rdoa" and the program's own default rate, and with "rh1_opt" and thresholds -1 (act at the first decision time) and 1 (never act); `OrderAgent.eval_oh` with "oh1", "odoa", and "oh1_opt" with -1 and 1. "Never" means no order before the failure.
The policy with perfect foresight is that of the article, Eqs. (5) and (6), as computed by `r_opt_pol` and `o_opt_pol`.

## 3. What the system does, and where the article says so

| Rule of the running machine | Place in the article |
|---|---|
| Lives are independent, normal with mean 225 and standard deviation 40; predictions come from the simulator of the article | Section 4 |
| Decisions every 10 time units, counted from the installation of the component | Section 2 ("time since a component has been installed") |
| A replacement is perfect and takes no time; the next component starts at once | Section 2 |
| Replacement decision: a spare is available; cost c_p before the failure, c_c = 100 after it | Section 2 |
| Ordering decision: the spare arrives 11 time units after the order; the component works until it fails and is replaced as soon as the spare is there | Section 2 |
| A spare in stock costs c_inv per unit of time until the failure; waiting for a spare costs c_unav = 1 per unit of time | Eqs. (24) and (25) |
| If the component fails before an order, the order is placed at the next decision time | Section 3.3 |
| The process continues once the spare has arrived | Section 3.3 |

Two statements of the article on time. A cycle is the interval between two successive replacements, and the performance is the limit of cost over time (Section 2, Eq. (1)); the decision tree lets the cost of the following process begin with the arrival of the spare (Eqs. (27) and (29)). In the same section, the length of a cycle for the ordering decision is set to the failure time,
which Eq. (35) uses as well. The program implements the second statement. It gives the cost per unit of operating time, a legitimate criterion; the article does not name it as such. The metric article on which the program builds (Kamariotis et al., 2024) has the same convention.

## 4. Questions

Q1 (step 1). Cost rate of the program against the record of the running machine, per unit of calendar time and per unit of operating time, for every policy and cost ratio. The limit of 1% of Study 1 is kept as a practical convention for "agrees"; it is not a label for the program.
Q2 (step 2). Cost and time of every single component against two sets of expected values from separate programs: the estimator that the article states (life as time), which shows whether the program follows its article, and the cycle between replacements.
Q3 (consequence). For the ordering decision: does the order of the two default policies of the article depend on the time base; which threshold of the simple policy is cheapest under each; and what does the choice cost on the calendar? A change of order counts only if both 95% intervals exclude zero.

Every outcome is reported, unchanged comparisons as prominently as changed ones.

## 5. Policies, cost ratios, samples

- The two default policies of the article for each decision are reported apart from the two bounding ones.
- Cost ratios: the 18 values of the program, 0.01 to 0.09 and 0.1 to 0.9 (c_p/c_c and c_inv/c_unav).
- Thresholds for Q3: 0.01 to 0.99 in steps of 0.01; the smallest one wins a tie. They are chosen on the first set of components and judged on a second set.
- 1,000,000 components per set in ten batches, seeds 2026123001 to 2026123010 and 2026123101 to 2026123110. The seed is given to the generator of the simulator and to the global generator of NumPy, from which the program draws its prediction errors.
- Lives of at most 21 time units are left out and counted (probability about 1.7e-7), because the article's order with perfect foresight does not exist for them.
- Intervals: normal, with standard errors from leaving out one batch at a time; both policies of a comparison use the same components.
- The perfect-foresight decisions of the article are rescored on the calendar and not optimized again, so a relative distance from them can be negative.

## 6. Verification

- Three programs for the running machine: a compiled event program, a plain queue of events, and one written by another programmer (named in Section S14 of the supplement) from the text of the source article alone. They must agree to 1e-9 in cost, calendar time, and operating time for 20,000 components, four policies, and three cost ratios.
- The program is used as intended if its relative distance from perfect foresight at a cost ratio of 0.1 agrees with the values read from Figs. 8 and 10 of the article: rh1 19 (18 to 20), doa for replacements 10.5 (10 to 11), oh1 398 (390 to 406), doa for orders 303 (298 to 308), in percent. Otherwise the experiment stops.
- Identity 1 + E[W]/E[T] for every policy, and the exact value for "never" by numerical integration.
- Hand-made lives at the boundaries: failure just after, just before, and exactly at a decision time, and a spare that arrives exactly at the failure.

## 7. Limits stated in advance

One program, chosen by the author; the difference was seen on reading; it concerns the definition of time; two of six steps; no external analyst; a grid of decision times fixed on the calendar is not tested.

## 8. Reporting

Article: Section 5.1, at most 110 words, in the order program follows its article, replacement account, ordering account per operating and per calendar time, consequence for the comparison of policies. Not a fifth error, not in Table 7. Abstract and highlights only if a comparison of the article changes. Supplement: one section with a table over the cost ratios.
Both articles are cited and the open program is acknowledged. The program of the other group is not copied but fetched from its source.
