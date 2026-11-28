# SARL-HHNAS implementation and result audit

This report distinguishes the original uploaded implementation and archived
NATS-Bench results from the corrected software and a proposed new experiment.
No corrected NATS-Bench experiment has been run here: the benchmark database
was not included. Synthetic benchmark checks are software tests only.

## What is verified in the supplied results

- The primary result CSV contains 630 runs: seven methods, three datasets,
  three budgets, and ten seeds. There are no duplicate primary run keys.
- All 630 primary runs record the requested architecture-query count and one
  final test query. This verifies the supplied counters, not an independent
  replay of NATS-Bench queries.
- All 54 paired Wilcoxon p-values and their within-condition Holm corrections
  were recomputed from the primary per-seed Search AUC values. They match the
  saved values exactly in this environment. Eight comparisons are significant.
- All nine Friedman statistics and p-values match the saved results to floating
  point precision (maximum statistic/p difference about 3.6e-15).
- Ordinary ablations match the full state in all five saved numerical outcomes
  for every one of the ten seeds, not just in their means and standard deviations.
- The three supplied checkpoints were inspected with tensor-only loading. Each
  records 100 episodes, 100 evaluations per episode, 10,000 source queries, and
  9,837 gradient updates. Source-query metadata agrees with the reported design.

## 1. Exploration largely bypasses the learned state-dependent policy

`agents/dqn.py` calculates epsilon from `agent.steps`, and increments that
counter only after a gradient update. Before replay reaches 64 transitions,
epsilon is exactly one. The exponential decay scale is 5,000 updates.

Replaying the original exploration and replay-buffer RNG logic for seeds 0--9:

| Budget | Gradient updates per run | Network-selected actions, all ten runs | All heuristic actions | Epsilon after the run |
| --- | ---: | ---: | ---: | ---: |
| 100 | 36 | 1 | 990 | 0.993185 |
| 250 | 186 | 41 | 2,490 | 0.965309 |
| 500 | 436 | 181 | 4,990 | 0.920669 |

At budget 100, nine seeds have zero network-selected actions. Seed 5 has one,
at its 80th heuristic decision (the 81st architecture evaluation).
These branch counts follow the original RNG control flow; they do not require
assuming what action the network predicts. Instrumented runs on the supplied
synthetic software-test benchmark confirmed changed masked inputs but identical
action sequences for full/minimal/no-budget variants at seeds 0 and 5.

The masks are applied to the input vector. The main short-horizon issue is that
network predictions almost never determine the action. Learning weights does
not make a random-branch decision state dependent. The existing comparisons
therefore do not isolate an advantage of state-aware action selection.

The corrected agent retains `epsilon_clock='updates'` by default for legacy
reproduction. It adds an explicit `decisions` option and logs random versus
network-selected actions. The new controlled runner uses a declared decision
clock, trains each state variant separately, and then evaluates frozen policies.
The new decay scale is an experimental setting, not a proven improvement.

## 2. Shuffled-state results have a search-RNG confound

The original `SearchCore.state()` uses `self.rng.shuffle()`. That same RNG drives
architecture changes and acceptance. Shuffling therefore changes subsequent
candidate generation even when every controller decision is random. A higher
negative-control result cannot be attributed only to disrupted state semantics.

The corrected version gives shuffling an independent RNG and reuses the recorded
next observation for the next action. Diagnostic logs expose current/next input
vectors so the transition can be checked directly. The old negative-control
results need to be rerun before using them to assess state information.

## 3. The FLOPs reference scale saturates

The actual complexity formula is:

`C = 0.5 * min(1, params/params_scale) + 0.5 * min(1, flops/flops_scale)`.

The experiment runners use `params_scale=10` and `flops_scale=10`. Every selected
architecture in the 1,170-row main CSV has FLOPs greater than or equal to 10, so
its FLOPs term equals one. This statement concerns the recorded final architectures;
it does not establish the values for every architecture queried during search.

The code therefore cannot be described as using fixed min-max normalization,
and the selected-model results do not establish meaningful FLOPs discrimination
from that capped term. FLOPs can still correlate with parameter count, producing
lower reported FLOPs when the parameter penalty changes.

`benchmark/costs.py` obtains reference maxima from architecture cost metadata
without reading validation or test accuracy. The new runner uses those scales.
It retains reference division rather than silently changing to min-max scaling.
Cost-aware experiments using new scales require new runs and new tables.

## 4. Methodology corrections required

| Item | Actual original implementation |
| --- | --- |
| Loss | `smooth_l1_loss`, i.e. Huber loss with the default threshold, not mean squared error. |
| Diversity | Mean Hamming distance from the current architecture to entries in its recent accepted-current history, not all-pairs distance among recent evaluated candidates. Rejection appends the unchanged current architecture. |
| Minimal state | `run_rq2_rq3.py` keeps indices 0, 1, and 2; `research_suite.py` keeps only indices 0 and 1. The corrected runner is aligned with the latter. |
| State masking | Zeroing selected entries while retaining 13 inputs. |
| Reward | `clip(100*(J_candidate-J_current) + 0.05*discovery_indicator, -1, 1)`. |
| Utility update | Exponential rate 0.3. |
| Stagnation scale | 20 evaluations. |
| Temperature | `0.20*(0.01/0.20)**(evaluations/budget)`, evaluated after incrementing the candidate count. |
| Search objective | Validation accuracy divided by 100 minus beta times reference-scaled complexity. |
| Benchmark protocol | `hp='200'`, `trial_seed=False`; CIFAR-10 search uses `cifar10-valid`, while final CIFAR-10 test access uses `cifar10` / `ori-test`. CIFAR-100 and ImageNet16-120 use `x-test` after selection. |
| REINFORCE baseline | Factorized categorical controller over six edges, not the recurrent controller of the original Zoph--Le method. |
| CF-HH baseline | Documented Choice-Function-style score, not a reproduction of the SPHH-NAS operator-string method. |
| Transfer checkpoint | Restores network, target network, optimizer and gradient-update count; replay and RNG are newly initialized by the final runner. Fine-tuning therefore starts with a different exploration level from scratch. |

The earlier manuscript equations for MSE, pairwise diversity and min-max costs
need correction to match this implementation. Alternatively, changing those
components is a new method version requiring new experimental results.

## 5. Search AUC has a different meaning when beta is positive

`rows['best_val']` is the validation accuracy of the incumbent selected by J.
At beta zero it is the best observed validation accuracy. At positive beta,
the incumbent can trade accuracy for complexity, so this trajectory can decrease.
`search_metrics()` averages this column. It is not necessarily the best-observed-
accuracy AUC described in the old experimental text.

For backward comparison the corrected code retains `search_auc` as the legacy
quantity and also names it `objective_incumbent_accuracy_auc`. It separately
records `best_seen_val` across all evaluated candidates and reports
`best_accuracy_auc` when those measurements are available. Old summary CSVs do
not contain enough candidate-level data to recover the latter for cost-aware runs.

## 6. Query and baseline qualifications

The original unique-candidate function could return a cached architecture after
its bounded retries. The corrected rare fallback selects an unvisited encoding
exactly or raises an explicit exhaustion error. The supplied primary counter
records nevertheless all match their stated budgets.

The diversity-restart fallback originally mutated the current architecture,
which need not satisfy the required distance from the incumbent. It now mutates
the incumbent on three distinct edges if random retries fail.

Direct baselines allow repeat benchmark queries, while hyper-heuristics resample
visited candidates. Equal benchmark calls therefore do not imply equal distinct
architectures. This policy must be described or studied separately; the patch
does not silently redesign the direct baselines.

## Corrections and validation

- Original suite: 9 tests passed in the local CPU environment.
- Corrected suite: 22 tests passed. It includes regression checks for state-RNG isolation, feature
  masks, exploration counters, strict candidate uniqueness, restart distance,
  replay/action observation consistency, separate AUC definitions, frozen-policy
  immutability, metadata-only cost calibration, Double DQN target selection and
  terminal masking, and absence of test queries during source training.
- The complete new controlled-runner path was exercised using synthetic data.
  Its output is explicitly marked `software_test_only=true`.
- The real NATS-Bench experiment has not been rerun. No better research results
  are claimed or supplied by this patch.

## Required new evidence

1. Keep the original uploaded project and raw results as the historical version.
2. Run a small diagnostic case and inspect actual inputs, Q-values, random/network
   decisions, and next-state continuity.
3. Train full, minimal and shuffled-state policies with equal training budgets,
   then evaluate frozen policies on independently seeded target searches.
4. Expand to the remaining ablations only after the first checks pass. Retain
   independent policy seeds and analyse target searches as nested observations.
5. Compare the resulting method with strong HH/evolutionary baselines while
   reporting training expense and each method's duplicate policy.
6. Rerun cost-aware experiments with unsaturated metadata-based reference scales
   and an explicitly named AUC measure. Report negative results if they persist.

Use `audit_existing_results.py` to reproduce the archived CSV checks. Use
`run_controlled_ablation.py` for a separate new protocol. Do not replace old
numbers with synthetic outputs or assume the corrected protocol must win.
