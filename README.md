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

The renewal rule agrees with machines that get a new tool after every failure. The mode-aware rule, which the first version of the article had presented as a correction, does not. Both rules are in one short file, `evaluator/accounting.py`.

To recompute the main results, from the scoring of the original experiment to the confirmatory comparison, the running machines, and the seeded faults, and to compare them with the stored result files (Python 3.12, about 5 minutes), fetch the other folders as well (about 160 MB):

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
| `experiments/study1_main_comparison/` | 200 replicates and two further mixes of failure modes under the renewal rule, exact long-run costs, running machines, order of the rows of AI4I |
| `experiments/study1_rule_audit/` | Selection and scoring with the renewal rule, tuned models, gates with better models |
| `experiments/study1_first_replicates/` | The earlier comparison with the withdrawn mode-aware rule |
| `experiments/study1_original/`, `study1_rescored/` | Simulator, episodes, and gate votes of the original experiment, and its results under both rules |
| `experiments/study1_product_types/` | Expected and simulated cost of the thresholds if machines keep one product type |
| `experiments/study1_side_analyses/` | Repeated selection, wear bands, and decomposition of the differences |
| `experiments/study2_calibration/` | Calibration of the multi-component study: programs, criteria, validation costs, bootstrap |
| `experiments/seeded_faults_1/`, `seeded_faults_2/` | Eight evaluators, all seeded faults, checks, established tests, results |
| `experiments/external_evaluator/` | Test of a published evaluator of another group |
| `plans/` | The plan of every experiment, fixed before its runs, with amendments |
| `code/`, `results/` | Tables and figures of the article; detector, attribution, and C-MAPSS checks |
| `PROVENANCE.csv` | SHA-256 of every program and result as it was run, and of the copy here |

## From the article to the programs

| Article | Program | Result file |
|---|---|---|
| Sections 3.2 and 4.1, order of the AI4I rows | `study1_main_comparison/src/table_order.py`, `mode_rates.py` | `table_order.json`, `mode_rates.json` |
| Fig. 2, least possible cost | `study1_main_comparison/src/exact.py` | `exact.json` |
| Table 6, Section 4.2 | `study1_original/src/run_e5.py`, `study1_rescored/src/rescore.py`, `study1_side_analyses/src/side.py` | `processed/*.csv` |
| Fig. 3(a), Section 4.3 | `study1_main_comparison/src/confirm.py`, `contrasts.py`, `outcomes.py` | `confirmatory.json`, `contrasts.json`, `outcomes.json` |
| Fig. 3(b) and (c) | `study1_main_comparison/src/running.py`, `running_summary.py` | `running.json` |
| Section 4.2 and Section S6, fleets with one product type per machine | `study1_product_types/src/fleet_types.py`, `fixed_types.py` | `fleet_types.json`, `fixed_types.json` |
| Fig. 4, Section 4.4 | `study1_rule_audit/src/renewal.py` | `renewal.json` in both folders |
| Fig. 5(c) and (d), Section 4.6 | `study2_calibration/src/run_cal1.py`, `independent_bootstrap_replay.py` | `metrics/*.json` |
| Tables 7 and 8 | `seeded_faults_1/src/inject.py`, `seeded_faults_2/src/inject2.py` | `summary.json` in both folders |
| Section 5.1, published evaluator | `external_evaluator/src/run_external.py`, `analyze_external.py` | `external.json` |
| All tables and data figures | `code/tables_main.py OUT`, `code/figures_main.py OUT`, `code/figure_errors.py OUT` | |

Program names are relative to `experiments/`, result files to the `results/` folder of the experiment. Fig. 5 as a whole is drawn by `code/figure_errors.py`.

## Simulate everything again

These steps repeat the simulations and take hours. Existing replicates are kept, so move the `raw` folder away first.

1. `python experiments/study1_main_comparison/src/run_v2.py 0 0 200`, then `run_v2.py 1 0 50` and `run_v2.py 2 0 50`: models, gates, and episodes of the replicates (about 2 hours in one process).
2. `python experiments/study1_rule_audit/src/renewal.py` selects all policies on validation data and scores them. Set `F08_PLAN=200,50,50`, `F08_RAW` to the path of `experiments/study1_main_comparison/raw`, and `F08_OUT` to the path of `experiments/study1_main_comparison`. Without these variables it repeats the earlier comparison.
3. `python experiments/study1_main_comparison/src/running.py run 0 200`, then `running_summary.py`: running machines (about 7 hours in one process).
4. `python experiments/study1_first_replicates/src/run_r1.py run`, `analyze.py`, and `recompute.py`: the earlier comparison.
5. `python experiments/seeded_faults_1/src/inject.py valid`, `inject.py mutate S1` to `S5`, `inject.py domain`, and `inject.py summary`: first experiment with seeded faults (about 1 hour).
6. `python experiments/seeded_faults_2/src/inject2.py agree`, `valid`, `mutate S6` to `S8`, `first`, `graded`, and `summary`: second experiment with seeded faults.
7. `python experiments/study2_calibration/src/run_cal1.py --phase generate`, then `fit` and `precision`: calibration of Study 2. It needs IMP-MARL in `experiments/study2_calibration/external/imp_marl` at the commit below, and NumPy 2.5.2, which it checks. The raw episodes and the fitted models (about 520 MB) are not stored here.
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

## Names in older files

The first version of the article called the mode-aware rule *corrected* and the renewal rule *original*. That correction is withdrawn. Files and keys from that time keep the names `corrected` and `original`, so that their digests stay valid. For the same reason three programs of Study 2 keep the prefix `independent_`; they are separate code by the same author and not a replication by another analyst.

## License and citation

MIT License for programs and results. AI4I, C-MAPSS, IMP-MARL, and the external evaluator have their own terms. To cite this repository, use `CITATION.cff`.
