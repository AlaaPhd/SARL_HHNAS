import csv
import json
import os
import time
import numpy as np
import torch
from benchmark.architecture import Architecture
from heuristics.llhs import LLH_NAMES
from agents.dqn import DDQNAgent
from search.core import SearchCore


class SARLHHNAS(SearchCore):
    def __init__(self, benchmark, cfg, agent=None):
        super().__init__(benchmark, cfg)
        self.agent = agent or DDQNAgent(cfg)

    def run(self, training=True, log_path=None, query_test=True,
            diagnostics=False):
        """One episode. Diagnostic vectors are optional and affect timing.

        best_val is accuracy of the objective-selected incumbent. At beta>0
        it is not necessarily the maximum observed accuracy. best_seen_val
        separately records the maximum accuracy over ALL evaluated candidates.
        """
        started = time.perf_counter()
        controller_time = 0.0
        cur = Architecture.random(self.rng)
        cm = self.eval(cur)
        best, bm = cur, cm
        evals, stagn = 1, 0
        best_seen = cm['val_acc']
        self.history.append(cur)

        def diagnostic(s=None, ns=None, qs=None):
            if not diagnostics:
                return {}
            return {
                'state': json.dumps([] if s is None else np.asarray(s).tolist()),
                'next_state': json.dumps([] if ns is None else np.asarray(ns).tolist()),
                'q_values': json.dumps([] if qs is None else qs),
            }

        rows = [{
            'evaluation': 1, 'arch': cur.to_nats_string(), 'llh': 'INIT',
            'reward': 0.0, 'accepted': 1,
            'candidate_val': cm['val_acc'], 'current_val': cm['val_acc'],
            'best_val': bm['val_acc'], 'best_seen_val': best_seen,
            'best_objective': self.objective(bm), 'epsilon': '', 'loss': '',
            'action_source': 'init', 'gradient_updates': self.agent.steps,
            'training_decisions': getattr(self.agent, 'decisions', 0),
            **dict(executed_llh="INIT", llh_attempts=0, duplicate_attempts=0, internal_substitutions=0, random_fallback=0, exact_unseen_fallback=0, random_attempts=0),
            **diagnostic(),
        }]
        stamp = time.perf_counter()
        state = self.state(cur, cm, best, bm, cm['val_acc']/100., stagn, evals)
        controller_time += time.perf_counter() - stamp
        while evals < self.c.budget:
            stamp = time.perf_counter()
            q_values = None
            if diagnostics:
                with torch.no_grad():
                    x = torch.tensor(state, dtype=torch.float32,
                                     device=self.agent.device).unsqueeze(0)
                    q_values = self.agent.online(x).squeeze(0).cpu().tolist()
            action, eps = self.agent.act(state, training)
            action_source = ('random' if self.agent.last_exploratory else 'network')
            controller_time += time.perf_counter() - stamp
            cand = self.unique_candidate(action, cur, best)
            nm = self.eval(cand)
            evals += 1
            oldj, newj, bestj = self.objective(cm), self.objective(nm), self.objective(bm)
            reward = (newj-oldj)*100.0 + (self.c.discovery_bonus if newj>bestj else 0.0)
            reward = float(np.clip(reward, -1, 1))
            accepted = self.accept(oldj, newj, evals)
            old_perf = cm['val_acc']/100.
            if accepted:
                cur, cm = cand, nm
            if newj > bestj:
                best, bm, stagn = cand, nm, 0
            else:
                stagn += 1
            best_seen = max(best_seen, nm['val_acc'])
            self.utilities[action] = ((1-self.c.utility_alpha)*self.utilities[action]
                                      + self.c.utility_alpha*reward)
            # This preserves the ORIGINAL accepted-history diversity definition.
            self.history.append(cur)
            stamp = time.perf_counter()
            next_state = self.state(cur, cm, best, bm, old_perf, stagn, evals)
            done = evals >= self.c.budget
            loss = None
            if training:
                self.agent.buffer.push(state.copy(), action, reward,
                                       next_state.copy(), done)
                loss = self.agent.learn()
            controller_time += time.perf_counter() - stamp
            rows.append({
                'evaluation': evals, 'arch': cand.to_nats_string(),
                'llh': LLH_NAMES[action], 'reward': reward,
                'accepted': int(accepted), 'candidate_val': nm['val_acc'],
                'current_val': cm['val_acc'], 'best_val': bm['val_acc'],
                'best_seen_val': best_seen, 'best_objective': self.objective(bm),
                'epsilon': eps, 'loss': loss if loss is not None else '',
                'action_source': action_source, 'gradient_updates': self.agent.steps,
                'training_decisions': getattr(self.agent, 'decisions', 0),
                **self.last_candidate_trace,
                **diagnostic(state, next_state, q_values),
            })
            # Reuse the same next observation for acting and replay.
            state = next_state
        elapsed = time.perf_counter() - started
        if log_path:
            os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
            with open(log_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        result = self.finalize(best, bm, rows, query_test=query_test)
        result.update(search_time_sec=elapsed, controller_time_sec=controller_time,
                      unique_evaluations=len(self.cache),
                      network_actions=sum(r['action_source']=='network' for r in rows),
                      random_actions=sum(r['action_source']=='random' for r in rows))
        return result
