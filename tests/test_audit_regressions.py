import math
import random
import numpy as np
import torch
from config import Config
from benchmark.architecture import Architecture, OPS
from benchmark.mock import MockBenchmark
from search.core import SearchCore
from search.sarl import SARLHHNAS
from agents.dqn import DDQNAgent
from heuristics.llhs import h6
from evaluation import search_metrics


def test_state_shuffle_does_not_change_architecture_rng():
    c = Config(seed=7, shuffle_state=True)
    core = SearchCore(MockBenchmark(), c)
    a = Architecture.random(random.Random(1))
    m = dict(val_acc=80., params=1., flops=100.)
    before = core.rng.getstate()
    core.state(a, m, a, m, .8, 0, 1)
    assert core.rng.getstate() == before


def test_mask_changes_only_requested_input_dimensions():
    a = Architecture.random(random.Random(1))
    m = dict(val_acc=80., params=1., flops=100.)
    core = SearchCore(MockBenchmark(), Config())
    full = core.state(a, m, a, m, .7, 3, 10)
    core.c.state_mask = (3, 5)
    masked = core.state(a, m, a, m, .7, 3, 10)
    keep = [i for i in range(13) if i not in (3, 5)]
    assert len(masked) == 13
    assert np.all(masked[[3, 5]] == 0)
    np.testing.assert_array_equal(full[keep], masked[keep])


def test_decision_epsilon_can_decay_before_first_gradient_update():
    cfg = Config(hidden=8, epsilon_clock='decisions', epsilon_decay_steps=10)
    agent = DDQNAgent(cfg, device='cpu')
    initial = agent.epsilon()
    for _ in range(10):
        agent.act(np.zeros(13), training=True)
    assert agent.steps == 0 and agent.decisions == 10
    assert agent.epsilon() < initial
    assert math.isclose(agent.epsilon(), .05+.95*math.exp(-1))
    agent.act(np.zeros(13), training=False)
    assert agent.decisions == 10


def test_legacy_update_clock_remains_available():
    agent = DDQNAgent(Config(hidden=8, epsilon_clock='updates'), device='cpu')
    for _ in range(3):
        agent.act(np.zeros(13), training=True)
    assert agent.epsilon() == 1.0


def test_exact_unvisited_fallback(monkeypatch):
    a = Architecture((OPS[0],)*6)
    core = SearchCore(MockBenchmark(), Config())
    core.eval(a)
    monkeypatch.setattr(Architecture, 'random', staticmethod(lambda rng: a))
    candidate = core.unique_candidate(0, a, a, max_attempts=0)
    assert candidate != a
    assert (candidate.ops, core.c.dataset) not in core.cache


def test_restart_fallback_respects_distance_from_incumbent(monkeypatch):
    best = Architecture((OPS[0],)*6)
    current = Architecture((OPS[1],)*6)
    monkeypatch.setattr(Architecture, 'random', staticmethod(lambda rng: best))
    candidate = h6(current, best, random.Random(2))
    assert candidate.distance(best) >= .5


def test_replay_next_observation_equals_next_action_observation():
    cfg = Config(budget=10, hidden=8, shuffle_state=True,
                 warmup=4, batch_size=4)
    result = SARLHHNAS(MockBenchmark(), cfg).run(
        training=True, query_test=False, diagnostics=True)
    import json
    rows = result['rows'][1:]
    for prev, nxt in zip(rows, rows[1:]):
        assert json.loads(prev['next_state']) == json.loads(nxt['state'])
    assert result['unique_evaluations'] == 10
    assert result['network_actions'] + result['random_actions'] == 9


def test_accuracy_auc_is_separate_from_cost_selected_incumbent_auc():
    result = {
        'best_val_acc': 75., 'test_acc': 74., 'params': 1., 'flops': 100.,
        'rows': [
            {'best_val': 80., 'best_seen_val': 80.},
            {'best_val': 75., 'best_seen_val': 80.},
        ],
    }
    m = search_metrics(result)
    assert m['search_auc'] == 77.5
    assert m['objective_incumbent_accuracy_auc'] == 77.5
    assert m['best_accuracy_auc'] == 80.


def test_frozen_search_does_not_update_controller_or_replay():
    model = SARLHHNAS(MockBenchmark(), Config(budget=8, hidden=8))
    before = {k: v.detach().clone() for k, v in model.agent.online.state_dict().items()}
    result = model.run(training=False, query_test=False)
    assert model.agent.steps == 0 and len(model.agent.buffer) == 0
    assert result['network_actions'] == 7
    assert all(torch.equal(v, before[k]) for k, v in model.agent.online.state_dict().items())


def test_cost_calibration_uses_cost_metadata_only():
    from benchmark.costs import reference_scales
    class API:
        def __len__(self): return 3
        def get_cost_info(self, index, dataset, hp):
            assert dataset == 'cifar100' and hp == '200'
            return dict(params=index+1., flops=20.*(index+1))
    class Bench:
        api, hp = API(), '200'
        def _datasets(self, dataset): return dataset, dataset
        def evaluate(self, *args): raise AssertionError('Accuracy access')
    assert reference_scales(Bench(), 'cifar100') == (3., 60.)


def test_double_dqn_uses_online_argmax_and_terminal_mask():
    cfg = Config(hidden=8, batch_size=1, warmup=1, gamma=.5, lr=0.)
    agent = DDQNAgent(cfg, device='cpu')
    with torch.no_grad():
        for net in (agent.online, agent.target):
            for p in net.parameters(): p.zero_()
        agent.online.net[-1].bias[:2] = torch.tensor([1., 2.])
        agent.target.net[-1].bias[:2] = torch.tensor([100., 3.])
    state = np.zeros(13, dtype=np.float32)
    agent.buffer.push(state, 0, 0., state, False)
    # Online chooses action 1; target evaluates it as 3. y=.5*3=1.5.
    # Huber loss of (Q=1, y=1.5) is .125, not a target-max update.
    assert math.isclose(agent.learn(), .125)
    agent.buffer.data.clear()
    agent.buffer.push(state, 0, 0., state, True)
    assert math.isclose(agent.learn(), .5)


def test_source_training_never_queries_test_metrics():
    from training import meta_train
    class Bench(MockBenchmark):
        def final_test(self, *args):
            raise AssertionError('Source training queried a test metric')
    cfg = Config(hidden=8, warmup=2, batch_size=2)
    agent, values = meta_train(Bench(), cfg, episodes=2, episode_budget=5)
    assert len(values) == 2 and len(agent.buffer) == 8


def test_legacy_exploration_counts_reproduce_original_short_horizon():
    from audit_existing_results import legacy_exploration_counts
    counts = legacy_exploration_counts(100)
    assert counts['network_actions_per_seed'] == [0,0,0,0,0,1,0,0,0,0]
    assert counts['updates_per_run'] == 36
