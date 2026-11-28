"""Cross-check logged accuracy and objectives against benchmark measurements."""
import numpy as np
import pytest
import re
from benchmark.architecture import Architecture
from benchmark.mock import MockBenchmark
from config import Config
from evaluation import search_metrics
from search.baselines import HHBaseline


@pytest.mark.parametrize('mode', ['random', 'greedy', 'choice'])
def test_logged_best_accuracy_and_objective_have_distinct_correct_definitions(mode):
    benchmark = MockBenchmark()
    cfg = Config(dataset='cifar100', budget=80, seed=9, beta=.5,
                 params_scale=10., flops_scale=200.)
    search = HHBaseline(benchmark, cfg, mode)
    result = search.run()
    # Independently evaluate every logged architecture rather than assuming the
    # logged candidate score or running maximum is correct.
    metrics = [benchmark.evaluate(Architecture(tuple(re.findall(r'([^|+~]+)~[0-9]+', row['arch']))), cfg.dataset)
               for row in result['rows']]
    accuracy = np.array([m['val_acc'] for m in metrics])
    objective = np.array([search.objective(m) for m in metrics])
    np.testing.assert_allclose([row['best_seen_val'] for row in result['rows']],
                               np.maximum.accumulate(accuracy))
    np.testing.assert_allclose([row['best_objective'] for row in result['rows']],
                               np.maximum.accumulate(objective))
    selected = benchmark.evaluate(result['best_arch'], cfg.dataset)
    assert search.objective(selected) == pytest.approx(objective.max())
    assert search_metrics(result)['best_accuracy_auc'] == pytest.approx(
        np.maximum.accumulate(accuracy).mean())
