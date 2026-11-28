"""Read-only audit of the supplied result CSVs; does not rerun NATS-Bench."""
import argparse
import json
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare


def legacy_exploration_counts(budget, seeds=range(10)):
    counts = []
    for seed in seeds:
        rng, updates, network_actions = random.Random(seed), 0, 0
        for length in range(1, budget):
            eps = .05+.95*math.exp(-updates/5000)
            if rng.random() < eps:
                rng.randrange(6)
            else:
                network_actions += 1
            if length >= 64:
                rng.sample(list(range(length)), 64)
                updates += 1
        counts.append(network_actions)
    return dict(budget=budget, network_actions_per_seed=counts,
                total_network_actions=sum(counts), total_actions=len(counts)*(budget-1),
                updates_per_run=updates, next_epsilon=.05+.95*math.exp(-updates/5000))


def audit(results):
    main = pd.read_csv(results/'raw/main_results.csv')
    methods = ['random','rea','reinforce','random-hh','greedy-hh','cf-hh','sarl-online']
    primary = main[main.method.isin(methods)]
    stored = pd.read_csv(results/'statistics/wilcoxon_holm_effect_sizes.csv')
    stored_f = pd.read_csv(results/'statistics/friedman_by_dataset_budget.csv')
    names = dict(zip(methods[:-1], ['Random Search','REA','REINFORCE',
                                  'Random-HH','Greedy-HH','CF-HH']))
    errors, ferrors, significant = [], [], 0
    conditions = 0
    for (dataset, budget), group in primary.groupby(['dataset','budget']):
        pivot = group.pivot(index='search_seed', columns='method', values='search_auc')
        pivot = pivot.reindex(columns=methods).sort_index()
        if pivot.isna().any().any():
            raise ValueError('Missing matched primary run')
        conditions += 1
        result = friedmanchisquare(*(pivot[m] for m in methods))
        saved = stored_f[(stored_f.dataset==dataset)&(stored_f.budget==budget)].iloc[0]
        ferrors.extend([abs(result.statistic-saved.friedman_chi2),
                        abs(result.pvalue-saved.p_value)])
        raw = np.array([wilcoxon(pivot['sarl-online'], pivot[m],
                       alternative='two-sided', zero_method='wilcox', method='auto').pvalue
                        for m in methods[:-1]])
        adjusted, previous = np.empty(len(raw)), 0.
        for rank, index in enumerate(raw.argsort()):
            previous = max(previous, (len(raw)-rank)*raw[index])
            adjusted[index] = min(1., previous)
        for m, p, corrected in zip(methods[:-1], raw, adjusted):
            saved = stored[(stored.dataset==dataset)&(stored.budget==budget)&
                (stored.comparison=='SARL-Online vs '+names[m])].iloc[0]
            errors.extend([abs(p-saved.p_raw),abs(corrected-saved.p_holm)])
            significant += int(corrected < .05)
    ablation = pd.read_csv(results/'raw/rq2_state_ablation.csv')
    columns = ['best_val_acc','test_acc','search_auc','params','flops']
    full = ablation[ablation.variant=='full'].set_index('seed')[columns].sort_index()
    equal = {}
    for variant, group in ablation.groupby('variant'):
        other = group.set_index('seed')[columns].sort_index()
        equal[variant] = int((other==full).all(axis=1).sum())
    return dict(
        primary_rows=len(primary),
        duplicated_primary_keys=int(primary.duplicated(
            ['dataset','budget','search_seed','method']).sum()),
        primary_query_counts_match_budget=bool((primary.search_queries==primary.budget).all()),
        primary_single_final_test=bool((primary.test_queries==1).all()),
        compared_pairwise_tests=len(errors)//2, max_saved_p_error=float(max(errors)),
        compared_friedman_tests=conditions, max_saved_friedman_error=float(max(ferrors)),
        significant_within_condition_holm=significant,
        ablation_identical_metrics_per_seed=equal,
        legacy_exploration=[legacy_exploration_counts(b) for b in [100,250,500]],
        main_selected_flops_saturated_at_scale_10=int((main.flops>=10.).sum()),
        total_main_rows=len(main),
        note='Counts replay the original exploration/replay RNG logic, not neural predictions. '
             'Numerical equality of saved statistics does not validate state-awareness claims.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default='results/final',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    report=audit(args.results)
    rendered=json.dumps(report,indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered+'\n')
