# Evaluator reliability in explanation-gated predictive maintenance

Programs, plans, and results for the article *Evaluator Reliability in Explanation-Gated Predictive Maintenance: A Case Study of Four Evaluation Errors and Candidate Checks* (Özkan Canay, Sakarya University). The article itself is not part of this repository.

The program that scores a maintenance policy can pass its tests and still be wrong. The article shows this for a rule that decides which failures are charged to a replaced tool. The rule agreed with hand-scored cases and with a second program, yet it counted some failures twice. Machines that run on after every replacement show it at once.

## Try it in one minute

NumPy is enough, and only the folder `evaluator/` is downloaded.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/canay/predictive-maintenance-twin.git
cd predictive-maintenance-twin
git sparse-checkout set evaluator
python run_checks.py quick
```

The first check lets machines run on under five replacement ages and prints the cost per cycle beside both accounting rules:

```text
  age  machine, new tool  renewal rule  mode-aware rule  machine, tool stays
   30             0.2538        0.2534           0.3147               0.2639
   50             0.2420        0.2402           0.2738               0.2500
   70             0.2398        0.2408           0.2496               0.2565
   90             0.2763        0.2753           0.2754               0.3515
 none             0.2765        0.2771           0.2771               0.3570
```

The renewal rule agrees with machines that get a new tool after every failure. The mode-aware rule, which keeps charging a replaced tool with failures that no replacement prevents, does not. Both rules are in one short file, `evaluator/accounting.py`.

To recompute the main results, from the scoring of the 15 shared evaluation pools to the confirmatory comparison, the running machines, and the seeded faults, and to compare them with the stored result files (Python 3.12, about 5 minutes), fetch the other folders as well (about 160 MB):

```bash
git sparse-checkout disable
pip install -r requirements.txt
python run_checks.py
```

Every check prints a line that starts with `ok` or `FAILED`. `python run_checks.py all` also rebuilds the selections of all 300 replicates with a second program (about 30 minutes).

## What is where

| Folder | Content |
|---|---|
| `evaluator/` | Both accounting rules, their tests, and the simulation that judges them |
| `experiments/tool_shared_pools/`, `tool_shared_pools_rescored/` | Tool replacement: simulator, episodes, and gate votes of the 15 shared evaluation pools, and their results under both rules |
| `experiments/tool_renewal_plan/` | Tool replacement, renewal plan: 200 replicates and two further mixes of failure modes, exact long-run costs, running machines, order of the rows of AI4I |
| `experiments/tool_mode_aware_plan/` | Tool replacement, mode-aware plan: 200 other replicates, selected and scored with the mode-aware rule |
| `experiments/tool_rule_audit/` | Selection and scoring with the renewal rule, tuned models, gates with better models |
| `experiments/tool_product_types/` | Expected and simulated cost of the thresholds if machines keep one product type |
| `experiments/tool_side_analyses/` | Repeated selection, wear bands, and decomposition of the differences |
| `experiments/multi_component_repair/` | Multi-component repair: programs, criteria, validation costs, bootstrap of the calibration |
| `experiments/seeded_faults_1/`, `seeded_faults_2/` | First and second seeded-fault series: eight evaluators, all faults, checks, established tests, results |
| `experiments/external_evaluator/` | Test of a published evaluator of another group |
| `plans/` | The plan of every experiment, fixed before its runs, with amendments, in the order in which they were written |
| `code/`, `results/` | Tables and figures of the article; detector, attribution, and C-MAPSS checks |
| `PROVENANCE.csv` | SHA-256 of every program and result as it was run, and of the copy here |

## From the article to the programs

| Article | Program | Result file |
|---|---|---|
| Sections 3.2 and 4.1, order of the AI4I rows | `tool_renewal_plan/src/table_order.py`, `mode_rates.py` | `table_order.json`, `mode_rates.json` |
| Fig. 2, least possible cost | `tool_renewal_plan/src/exact.py` | `exact.json` |
| Table 6, Section 4.2 | `tool_shared_pools/src/run_e5.py`, `tool_shared_pools_rescored/src/rescore.py`, `tool_side_analyses/src/side.py` | `processed/*.csv` |
| Fig. 3(a), Section 4.3 | `tool_renewal_plan/src/confirm.py`, `contrasts.py`, `outcomes.py` | `confirmatory.json`, `contrasts.json`, `outcomes.json` |
| Fig. 3(b) and (c) | `tool_renewal_plan/src/running.py`, `running_summary.py` | `running.json` |
| Section 4.2 and Section S6, fleets with one product type per machine | `tool_product_types/src/fleet_types.py`, `fixed_types.py` | `fleet_types.json`, `fixed_types.json` |
| Fig. 4, Section 4.4 | `tool_rule_audit/src/renewal.py` | `renewal.json` in both folders |
| Section S7, mode-aware plan | `tool_mode_aware_plan/src/analyze.py` | `primary.json`, `secondary.json` |
| Fig. 5(c) and (d), Section 4.6 | `multi_component_repair/src/run_cal1.py`, `independent_bootstrap_replay.py` | `metrics/*.json` |
| Tables 7 and 8 | `seeded_faults_1/src/inject.py`, `seeded_faults_2/src/inject2.py` | `summary.json` in both folders |
| Section 5.1, published evaluator | `external_evaluator/src/run_external.py`, `analyze_external.py` | `external.json` |
| All tables and data figures | `code/tables_main.py OUT`, `code/figures_main.py OUT`, `code/figure_errors.py OUT` | |

Program names are relative to `experiments/`, result files to the `results/` folder of the experiment. Fig. 5 as a whole is drawn by `code/figure_errors.py`.

## Simulate everything again

These steps repeat the simulations and take hours. Existing replicates are kept, so move the `raw` folder away first.

1. `python experiments/tool_renewal_plan/src/run_v2.py 0 0 200`, then `run_v2.py 1 0 50` and `run_v2.py 2 0 50`: models, gates, and episodes of the replicates (about 2 hours in one process).
2. `python experiments/tool_rule_audit/src/renewal.py` selects all policies on validation data and scores them. Set `F08_PLAN=200,50,50`, `F08_RAW` to the path of `experiments/tool_renewal_plan/raw`, and `F08_OUT` to the path of `experiments/tool_renewal_plan`. Without these variables it selects and scores the replicates of the mode-aware plan with the renewal rule.
3. `python experiments/tool_renewal_plan/src/running.py run 0 200`, then `running_summary.py`: running machines (about 7 hours in one process).
4. `python experiments/tool_mode_aware_plan/src/run_r1.py run`, `analyze.py`, and `recompute.py`: the comparison under the mode-aware plan.
5. `python experiments/seeded_faults_1/src/inject.py valid`, `inject.py mutate S1` to `S5`, `inject.py domain`, and `inject.py summary`: first seeded-fault series (about 1 hour).
6. `python experiments/seeded_faults_2/src/inject2.py agree`, `valid`, `mutate S6` to `S8`, `first`, `graded`, and `summary`: second seeded-fault series.
7. `python experiments/multi_component_repair/src/run_cal1.py --phase generate`, then `fit` and `precision`: calibration of the multi-component repair experiment. It needs IMP-MARL in `experiments/multi_component_repair/external/imp_marl` at the commit below, and NumPy 2.5.2, which it checks. The raw episodes and the fitted models (about 520 MB) are not stored here.
8. The published evaluator of another group is not copied here. Fetch it from its source and run the test (about 20 minutes on five processors):

   ```bash
   git clone https://github.com/Dakout/leaf_it_to_renewal experiments/external_evaluator/external/leaf_it_to_renewal
   git -C experiments/external_evaluator/external/leaf_it_to_renewal checkout 6101479d16121a85d23d202881aed8773f63df1e
   for i in 1 2 3 4 5 6 7 8 9 10; do
     python experiments/external_evaluator/src/run_external.py $i      # first set of components
     python experiments/external_evaluator/src/run_external.py $i 1    # second set, on which chosen thresholds are judged
   done
   python experiments/external_evaluator/src/analyze_external.py
   ```

The detector, attribution, and C-MAPSS checks are the scripts `code/stage0_data.py` to `code/stage14_model_seed_audit.py`, run in the order of their numbers, and `code/run_cmapss_external_validation.py`; they write to `results/`.

## Data

The data are not redistributed.

- **AI4I 2020:** `code/stage0_data.py` fetches it from OpenML (`data_id=42890`) into `data/ai4i2020.csv`. Source: UCI Machine Learning Repository, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C).
- **C-MAPSS:** [CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) of NASA; place the files of `CMAPSSData.zip` under `data/cmapss/`.
- **IMP-MARL:** [github.com/moratodpg/imp_marl](https://github.com/moratodpg/imp_marl), commit `f6ee772ea4ec97be174360aa64faab18cb1e1dad`.

## Names in the plans and result files

Plans, programs, and result files keep the names of the day on which they were written, so that their digests stay valid.

| Name in a file | Name in the article |
|---|---|
| `original`, `legacy` rule or evaluator | Renewal rule |
| `corrected` rule or evaluator | Mode-aware rule |
| `r0`, `E5`, original experiment, Study 1 | Tool-replacement experiment, 15 shared evaluation pools |
| `V1`, first replicates | Mode-aware plan |
| `V2`, new replicates | Renewal plan |
| `CAL1`, Study 2 | Multi-component repair experiment |
| `scalar`, matched scalar, raw-wear gate | Policy without a gate, validation-matched threshold, wear gate |
| First version of the checks, `C1` | Basic checks |
| `independent_` before a file name | Separate code by the same author, not a replication by another analyst |

Change note: the version of the article that was first submitted presented the mode-aware rule as a correction of the renewal rule. This interpretation is withdrawn, because the mode-aware rule counts some failures twice.

## License and citation

MIT License for programs and results. AI4I, C-MAPSS, IMP-MARL, and the external evaluator have their own terms. To cite this repository, use `CITATION.cff`.
