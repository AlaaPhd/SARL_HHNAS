# SARL-HHNAS

## SARL-HHNAS: A State-Aware Reinforcement Learning Hyper-Heuristic for Cost-Efficient Neural Architecture Search

**Authors:** ALAA KHUDHAIR ABBAS, SABA ALAA ABDULWAHHAB, ESAM TAHA YASSEN, AND BELAL AL-KHATEEB

**SARL-HHNAS** is a research framework for Neural Architecture Search (NAS) that combines **reinforcement learning** with **hyper-heuristic search**.

Rather than directly constructing an architecture with reinforcement learning, SARL-HHNAS uses a controller designed to select low-level search heuristics according to the search state.

The main idea is:

> **Learn search knowledge, not only an architecture.**

The framework uses a **Double Deep Q-Network (DDQN)** as a high-level heuristic selector. At each decision, the epsilon-greedy selector chooses one of six low-level architecture search heuristics, either randomly or through the DDQN. The selected heuristic modifies the current neural architecture, and the resulting architecture is evaluated using **NATS-Bench**.

The implementation supports accuracy-oriented search, cost-aware search, state-ablation experiments, multiple search baselines, and transfer of learned heuristic-selection policies between classification tasks.

---

## Overview

Traditional NAS methods generally search directly over neural architectures. This can require a large number of architecture evaluations and may repeatedly apply similar search operations without explicitly learning which search strategy is suitable for the current search condition.

SARL-HHNAS introduces an additional decision level:

```text
Search State
     │
     ▼
┌───────────────────────┐
│   DDQN High-Level     │
│   Heuristic Selector  │
└───────────┬───────────┘
            │
            ▼
      Select H1 ... H6
            │
            ▼
┌───────────────────────┐
│ Low-Level NAS         │
│ Heuristic             │
└───────────┬───────────┘
            │
            ▼
     Candidate Architecture
            │
            ▼
       NATS-Bench
            │
            ▼
 Validation Performance
            │
            ▼
 Objective / Reward
            │
            ▼
 Acceptance Decision
            │
            └──────────► Search State
```

The high-level agent is designed to learn a heuristic-selection policy rather than directly predict an architecture. In the tested short online searches, random exploration remains dominant.

---
## Correspondence Between Figure 1 and Implementation

The following figure illustrates the SARL-HHNAS framework
presented in the associated manuscript.

![SARL-HHNAS Framework](SARL_HHNAS_Framework.png)

**Figure 1.** Architecture of the proposed SARL-HHNAS framework.

The following table connects the main components of Figure 1
to their corresponding source files.

| Figure 1 Component | Implementation File | Description |
|---|---|---|
| Architecture representation | `benchmark/architecture.py` | Architecture encoding and structural distance |
| Search state (13 inputs) | `search/core.py`, `search/sarl.py` | Construction of search features and heuristic utility scores |
| Double DQN controller | `agents/dqn.py` | Online and target networks, experience replay, and policy learning |
| High-level heuristic selection | `search/sarl.py`, `agents/dqn.py` | Epsilon-greedy selection of H1–H6 |
| Low-level heuristic pool | `heuristics/llhs.py` | Implementation of the six architecture modification operators |
| Candidate generation | `search/core.py`, `heuristics/llhs.py` | Architecture modification and duplicate handling |
| Architecture evaluation | `benchmark/nats.py` | NATS-Bench architecture queries |
| Cost-aware objective | `search/core.py`, `config.py` | Validation accuracy and architecture complexity |
| Reward calculation | `search/core.py`, `search/sarl.py` | Objective improvement and incumbent improvement reward |
| Candidate acceptance | `search/core.py` | Acceptance of improving and non-improving candidates |
| State transition | `search/sarl.py` | Search-state updates and reinforcement-learning transitions |
| Policy training and transfer | `training.py` | Source-policy training and target-task reuse |
| Experimental configuration | `config.py` | Search budgets and controller parameters |
| Performance evaluation | `evaluation.py` | Accuracy, Search AUC, and search performance metrics |

### Search Process

The implementation follows the main stages illustrated in Figure 1:

1. Initialize an architecture and construct the search state.
2. Select a low-level heuristic through the epsilon-greedy controller.
3. Generate an unseen candidate architecture.
4. Evaluate the candidate using NATS-Bench.
5. Calculate the objective value and reward.
6. Apply the candidate acceptance mechanism.
7. Update the search state and controller.
8. Repeat until the architecture-evaluation budget is exhausted.

The final selected architecture is evaluated on the test set
after the search terminates.
# Main Features

The framework currently provides:

- State-aware hyper-heuristic neural architecture search
- Double Deep Q-Network (DDQN) heuristic selection
- Six low-level NAS heuristics
- NATS-Bench topology search space support
- NAS-Bench-201 architecture representation
- CIFAR-10 experiments
- CIFAR-100 experiments
- ImageNet16-120 experiments
- Validation-only architecture selection
- Final test evaluation after search
- Duplicate architecture avoidance
- Probabilistic acceptance of non-improving solutions
- Accuracy-oriented search
- Cost-aware architecture search
- Policy meta-training
- Frozen policy transfer
- Fine-tuned policy transfer
- State-ablation experiments
- Multiple NAS and hyper-heuristic baselines
- Query-budget-controlled experiments
- Search trajectory logging
- Reproducible random seeds
- Per-run checkpointing and resumption for supported runners
- Independent shuffled-state control
- Direct logging of random and network-based decisions
- Selected/executed operator and fallback diagnostics

---

# Search Space

SARL-HHNAS uses the **NATS-Bench Topology Search Space (TSS)**, corresponding to the NAS-Bench-201 topology space.

The search space contains:

```text
15,625 architectures
```

Each architecture is represented as a four-node cell containing six directed edges.

Each edge can contain one of five operations:

```text
none
skip_connect
nor_conv_1x1
nor_conv_3x3
avg_pool_3x3
```

An architecture is internally represented as:

```python
Architecture(
    ops=(
        op_1,
        op_2,
        op_3,
        op_4,
        op_5,
        op_6
    )
)
```

The six operations correspond to the NAS-Bench-201 edge order:

```text
0 → 1
0 → 2
1 → 2
0 → 3
1 → 3
2 → 3
```

---

# Benchmark Tasks

Experiments are supported on three classification tasks:

| Dataset | Search dataset used by NATS-Bench |
|---|---|
| CIFAR-10 | `cifar10-valid` |
| CIFAR-100 | `cifar100` |
| ImageNet16-120 | `ImageNet16-120` |

During architecture search, SARL-HHNAS uses **validation performance only**.

Test accuracy is not used for:

- reinforcement-learning rewards;
- architecture acceptance;
- incumbent selection;
- heuristic selection;
- meta-training;
- policy learning.

The test performance of the selected architecture is queried only after the architecture search has finished.

This separation prevents test-set information from influencing the search procedure.

---

# SARL-HHNAS Architecture

The framework contains two main search levels.

## High-Level Search

A DDQN agent determines which low-level heuristic should be applied.

The neural network used by the agent is:

```text
13-dimensional search state
        │
        ▼
Linear(13, 128)
        │
       ReLU
        │
Linear(128, 128)
        │
       ReLU
        │
Linear(128, 6)
        │
        ▼
Q(H1), Q(H2), ..., Q(H6)
```

The action with the highest estimated Q-value is selected during exploitation.

During training, epsilon-greedy exploration is used.

---

# Search State

The high-level agent observes a 13-dimensional state vector:

```text
[p_t,
 Δp_t,
 Δ_best,
 g_t,
 d_t,
 b_t,
 c_t,
 u1,
 u2,
 u3,
 u4,
 u5,
 u6]
```

The state describes several aspects of the current search process, including:

- current architecture performance;
- recent performance change;
- difference from the current best solution;
- search stagnation;
- architecture diversity;
- remaining search budget;
- architecture complexity;
- historical utility of each low-level heuristic.

The minimal-state variant retains the first three performance inputs and masks the remaining ten inputs; the network input width remains 13. The independent shuffled-state control permutes inputs with a separate seeded generator. Diversity is the mean normalized Hamming distance from the current architecture to entries in the history window (including repeated entries after rejection); an empty window returns 1. These inputs allow state-dependent selection during network-based decisions, but the online ablation does not establish a benefit from additional features.

---

# Low-Level Heuristics

Six low-level heuristics are available.

## H1 — Single-Edge Mutation

Randomly selects one architecture edge and replaces its operation with another valid operation.

```text
H1_single
```

## H2 — Two-Edge Mutation

Randomly selects two different edges and mutates both operations.

```text
H2_double
```

## H3 — Operation Swap

Selects two edges containing different operations and exchanges their operations.

```text
H3_swap
```

## H4 — Best-Guided Mutation

Selects an edge that differs from the current best architecture and replaces its operation with the corresponding operation from the best architecture.

```text
H4_guided
```

## H5 — Three-Edge Perturbation

Randomly selects three architecture edges and mutates their operations.

```text
H5_triple
```

## H6 — Diversity Restart

Generates a random architecture sufficiently different from the current best architecture.

```text
H6_restart
```

These heuristics provide different levels of exploration and exploitation.

---

# Duplicate Handling

The framework attempts to avoid wasting benchmark evaluations on previously evaluated architectures.

When a low-level heuristic generates a duplicate architecture, the framework resamples the heuristic output before querying NATS-Bench.

The current procedure uses:

```text
20 low-level heuristic attempts
```

followed by up to:

```text
200 random unvisited architecture attempts
```

if necessary.

If all 200 random attempts fail, the implementation samples from the remaining unseen search space. H3 and H4 may internally substitute H1; H6 may substitute a three-edge mutation of the incumbent after 100 unsuccessful restart attempts. Duplicate generation itself does not consume the architecture evaluation budget. Selected actions and executed modifications are recorded separately; internal substitutions count attempts, whereas random fallback counts decisions.

---

# Search Objective

The general architecture objective is:

$$
J(A)=p_{\mathrm{val}}(A)-\beta C(A)
$$

where:

- $p_{\mathrm{val}}(A)=P_{\mathrm{val}}(A)/100$ is normalized validation accuracy (when the benchmark reports percentages);
- $C(A)$ is normalized architecture complexity;
- $\beta$ controls the trade-off between predictive performance and computational cost.

When:

$$
\beta=0,
$$

the search focuses on validation performance.

When:

$$
\beta>0,
$$

architecture complexity is incorporated into the search objective.

The complexity term is the equally weighted sum of clipped parameter and FLOPs ratios to fixed reference scales. The RQ3 reference scales are 1.537396 M parameters and 220.12554 M FLOPs, obtained from cost metadata without accuracy queries.

---

# Reward

After applying a selected heuristic, the reinforcement-learning agent receives a reward based on the change in the architecture objective.

The reward is defined as:

$$R_t = \mathrm{clip}\left(\kappa[J(A_{\mathrm{cand}})-J(A_t)]+R_{\mathrm{best}},-1,1\right)$$

where:

- $J(A_{\mathrm{cand}})$ is the objective value of the candidate architecture.
- $J(A_t)$ is the objective value of the current architecture.
- $\kappa$ is the reward scaling factor.
- $R_{\mathrm{best}}$ is the additional reward for discovering a new best architecture.

Reward clipping restricts the reward to the interval $[-1,1]$ to stabilize DDQN learning.

# Move Acceptance

SARL-HHNAS separates **heuristic selection** from **move acceptance**.

The reinforcement-learning agent selects the low-level heuristic.

The acceptance mechanism then determines whether the generated architecture becomes the current architecture.

A candidate with a non-decreasing objective is accepted directly.

A deteriorating candidate may still be accepted probabilistically according to a temperature-dependent rule. The incumbent is maintained separately.

This mechanism allows the search to escape local search regions while preserving exploitation of promising architectures.

---

# Double Deep Q-Network

The current DDQN configuration includes:

| Parameter | Value |
|---|---:|
| State dimension | 13 |
| Number of actions | 6 |
| Hidden units | 128 |
| Hidden layers | 2 |
| Discount factor $\gamma$ | 0.95 |
| Learning rate | $10^{-3}$ |
| Replay-buffer size | 10,000 |
| Batch size | 64 |
| Initial epsilon | 1.00 |
| Epsilon lower limit | 0.05 |
| Epsilon decay steps | 5,000 |
| Target-network update | 100 |
| Gradient clipping | 1.0 |
| Warm-up size | 64 |
| Training loss | Smooth L1 (transition threshold 1) |

DDQN uses the online network for action selection and the target network for target-value estimation. The original online protocol uses $\epsilon(n_u)=0.05+0.95\exp(-n_u/5000)$, where $n_u$ counts completed gradient updates. Frozen evaluation uses no exploration or parameter updates. The additional trained-state experiment uses a distinct decision-based decay schedule with constant 1000.

---

# Policy Meta-Training

SARL-HHNAS supports learning heuristic-selection knowledge before applying the policy to a target search task.

For example:

```text
CIFAR-10
    │
    ▼
Meta-training
    │
    ▼
Learned DDQN heuristic-selection policy
    │
    ├────────► CIFAR-100
    │
    └────────► ImageNet16-120
```

Importantly, source-task meta-training uses validation information only.

No final test query is performed during policy meta-training.

---

# Transfer Modes

Three SARL configurations can be studied.

## SARL-Online

The DDQN policy learns during the target architecture search without using a previously meta-trained policy.

```text
SARL-Online
```

## SARL-Meta-Frozen

A policy learned on a source task is transferred to the target task without updating its learned parameters during target search.

```text
SARL-Meta-Frozen
```

This evaluates direct transfer of heuristic-selection knowledge.

## SARL-Meta-Finetune

A meta-trained policy initializes the target search and continues learning during the target task.

```text
SARL-Meta-Finetune
```

This evaluates whether transferred heuristic-selection knowledge can be adapted to the target search environment.

---

# Search Cost

The framework distinguishes the cost of target architecture search from the cost of learning the reusable search policy.

Online search cost is defined as:

$$C_{\mathrm{online}}=C_{\mathrm{search}}$$

The total cost including meta-training for one target search is:

$$C_{\mathrm{total}}=C_{\mathrm{meta}}+C_{\mathrm{search}}$$

When one learned policy is reused across $n$ target searches with equal query budgets, its amortized cost per search can be expressed as:

$$C_{\mathrm{amortized}}(n)=\frac{C_{\mathrm{meta}}}{n}+C_{\mathrm{search}}$$

These costs count benchmark queries, not elapsed time or independent network training. Benchmark preparation and cost-metadata scanning are separate costs.

---

# Baselines

The framework currently supports the following search methods:

```text
Random Search
Regularized Evolution (REA)
REINFORCE
Random-HH
Greedy-HH
CF-HH
SARL-Online
SARL-Meta-Frozen
SARL-Meta-Finetune
```

### Random-HH

Randomly selects one of the six low-level heuristics.

### Greedy-HH

Uses historical heuristic rewards and selects the heuristic with the highest estimated mean reward.

### CF-HH

Uses a choice-function-style score combining:

- individual heuristic performance;
- pairwise heuristic information;
- heuristic recency.

`CF-HH` in this repository should be interpreted as the implemented choice-function-style hyper-heuristic baseline. It is not presented as an exact reproduction of another published algorithm unless explicitly stated.

---

# Experimental Questions

The framework is designed to investigate the following research questions.

### RQ1 — Search Effectiveness

How effectively does SARL-HHNAS search for high-performing neural architectures compared with direct NAS and hyper-heuristic baselines?

### RQ2 — State Awareness

How much does the state-aware representation contribute to the performance of reinforcement-learning heuristic selection?

### RQ3 — Cost-Aware Search

How does incorporating architecture complexity into the objective affect the trade-off between predictive performance and computational cost?

### RQ4 — Search Efficiency

How efficiently does SARL-HHNAS use a limited architecture-evaluation budget compared with alternative search strategies?

### RQ5 — Policy Transfer

To what extent can heuristic-selection knowledge learned on one neural architecture search task generalize or adapt to unseen classification tasks?

---

# Evaluation Metrics

The experimental framework supports metrics including:

- Best validation accuracy
- Final selected-architecture test accuracy
- Search AUC
- Validation regret
- Evaluations-to-target
- Search time
- Controller time
- Number of architecture queries
- Parameters
- FLOPs
- Architecture complexity
- Heuristic-selection frequency
- Heuristic utility
- Search trajectory

### Search AUC

At beta = 0, Search AUC is the arithmetic mean of the running best validation accuracy over all budgeted evaluations, including initialization. For positive beta, the implementation distinguishes objective-incumbent accuracy AUC from best-observed accuracy AUC.

This is useful for evaluating how quickly a method discovers strong architectures.

---

# Experimental Reproducibility

The implementation separates:

```text
policy seed
```

from:

```text
search seed
```

to distinguish variation caused by policy learning from variation caused by target architecture search.

The DDQN implementation also uses seeded random-number generation for:

- epsilon-greedy action selection;
- replay-buffer sampling;
- NumPy operations;
- PyTorch initialization and learning.

Supported online runners save results incrementally and resume completed individual runs. The separately trained-state runner requires a fresh output directory; full training checkpoint resumption is not supported.

---

# Project Structure

```text
SARL_HHNAS/
│
├── agents/
│   └── dqn.py
│
├── benchmark/
│   ├── architecture.py
│   └── nats.py
│
├── heuristics/
│   └── llhs.py
│
├── search/
│   ├── core.py
│   ├── sarl.py
│   ├── baselines.py
│   └── direct_baselines.py
│
├── config.py
├── evaluation.py
├── experiments.py
├── training.py
├── research_suite.py
├── run_research.py
├── run_final_experiments.py
├── run_reviewer_diagnostics.py
├── summarize_reviewer.py
├── run_controlled_ablation.py
├── summarize_trained_reviewer.py
├── run_convergence.py
├── run_llh_behavior.py
├── run_rq3_cost_aware_v2.py
├── plot_results.py
├── Reviewer_Final.ipynb
├── README_REVIEWER_FINAL.md
├── requirements.txt
├── tests/
│
└── results/
    ├── reviewer_final/
    │   ├── online_state/
    │   ├── controller/
    │   └── trained_state/
    └── final/
        ├── checkpoints/
        ├── logs/
        ├── raw/
        ├── summaries/
        ├── statistics/
        └── figures/
```

---

# Installation

The implementation is written in Python and uses PyTorch and the NATS-Bench API.

A typical environment requires:

```bash
pip install -r requirements.txt
pip install nats-bench==1.8
```

Clone the repository:

```bash
git clone https://github.com/AlaaPhd/SARL_HHNAS.git
cd SARL_HHNAS
```

The NATS-Bench data must be obtained separately from the official NATS-Bench distribution.

---

# NATS-Bench Setup

For memory-efficient experiments, the project can use the extracted NATS-Bench TSS simple archive with:

```python
from nats_bench import create

api = create(
    "/path/to/NATS-tss-v1_0-3ffb9-simple",
    "tss",
    fast_mode=True,
    verbose=False
)
```

The expected topology search space contains:

```text
15625 architectures
```

Using the simple archive with `fast_mode=True` avoids loading the complete benchmark database into memory.

---

# Running the Experiments

For the original protocol, inspect the hard-coded PROJECT and NATS_DIR paths in `run_final_experiments.py` and set them to your local directories before running. Preserve archived results. The main runner can then be executed with:

```bash
python run_final_experiments.py
```

The runner supports incremental result saving and can skip completed configurations after interruption.

Typical experiment settings include:

```text
Datasets:
    CIFAR-10
    CIFAR-100
    ImageNet16-120

Search budgets:
    100
    250
    500

Methods:
    Random
    REA
    REINFORCE
    Random-HH
    Greedy-HH
    CF-HH
    SARL-Online
    SARL-Meta-Frozen
    SARL-Meta-Finetune
```

Experimental settings used for a particular publication should be taken from the corresponding experiment configuration and released result files rather than assumed from this README.

---

# Reviewer Revision Experiments

The primary comparison consists of 630 runs (seven methods, three datasets, three budgets and ten search seeds). The revision adds separate diagnostic experiments; these do not replace the original results.

## Google Colab setup (already extracted folder)

```python
from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
import os, subprocess, sys
PROJECT = Path("/content/drive/MyDrive/SARL_HHNAS_Final")
NATS = Path("/content/drive/MyDrive/NATS_Bench/TSS_FAST/NATS-tss-v1_0-3ffb9-simple")
assert PROJECT.is_dir() and NATS.is_dir()
os.chdir(PROJECT)
OUT = PROJECT / "results" / "reviewer_final"
OUT.mkdir(parents=True, exist_ok=True)
def run(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)
```

Install dependencies and run `python -m pytest -q` before research experiments. The supplied reviewer notebook originally extracts a ZIP; replace its first cell with the folder setup above if the project is already extracted. The bounded benchmark cache targets NATS-Bench 1.8.

## Online state controls (50 runs)

```python
run("run_reviewer_diagnostics.py", "--stage", "online_state", "--nats-path", NATS, "--output", OUT/"online_state")
run("summarize_reviewer.py", "--input", OUT/"online_state")
```

## Controller and fallback diagnostics (90 runs)

```python
run("run_reviewer_diagnostics.py", "--stage", "controller", "--nats-path", NATS, "--output", OUT/"controller")
run("summarize_reviewer.py", "--input", OUT/"controller")
```

These two runners use the original update-based schedule, beta = 0 and matched search seeds 0–9. They support per-run resumption. Do not run concurrent jobs in the same output directory.

## Separately trained state policies

The additional same-task CIFAR-100 protocol trains three variants (full, minimal and independently shuffled state), each with three policy seeds (1000–1002), 100 episodes and 100 queries per episode. Frozen evaluation uses ten search seeds per policy at B = 100. It uses a decision-based training decay constant of 1000 and metadata-based complexity scales; it is distinct from the original online and cross-task transfer protocols.

Only run the following training command if the results are not already available. The runner requires a fresh output directory.

```python
TRAIN = OUT/"trained_state"
assert not TRAIN.exists(), "Check existing results before starting training."
run("run_controlled_ablation.py", "--nats-path", NATS, "--dataset", "cifar100", "--budgets", 100, "--variants", "full", "minimal", "shuffled_state", "--episodes", 100, "--episode-budget", 100, "--policy-seeds", 1000, 1001, 1002, "--max-cached-architectures", 2, "--epsilon-decay-steps", 1000, "--output", TRAIN)
run("summarize_trained_reviewer.py", "--input", TRAIN)
```

## Results supplied for the revision

The following values are from the reported experimental summaries, not mock tests. They do not imply that the corresponding CSV files are already uploaded to GitHub.

### Primary comparison

At B = 250, mean test accuracies are 94.37%, 73.51% and 46.80% on CIFAR-10, CIFAR-100 and ImageNet16-120. Eight of 54 paired Search-AUC comparisons are significant after Holm correction within each six-comparison dataset–budget family. Five favor SARL-HHNAS over Random Search and three over REINFORCE-NAS. No significant advantage is established over REA or the alternative HH selectors.

### Online state controls (CIFAR-100, B = 100)

| Configuration | Validation accuracy (%) | Test accuracy (%) | Search AUC |
|---|---:|---:|---:|
| Full | 73.1710 ± 0.3927 | 73.1083 ± 0.4992 | 71.5086 ± 0.5769 |
| Minimal | 73.1710 ± 0.3927 | 73.1083 ± 0.4992 | 71.5086 ± 0.5769 |
| Independent shuffled | 73.1710 ± 0.3927 | 73.1083 ± 0.4992 | 71.5086 ± 0.5769 |
| Random-HH | 73.0430 ± 0.3686 | 72.8833 ± 0.5265 | 71.4478 ± 0.5945 |
| CF-HH | 72.7277 ± 1.1257 | 72.6697 ± 1.0865 | 71.1642 ± 0.9262 |

All four full-state comparisons have Holm-adjusted p = 1.0000 (a separate four-test family). The original shared-stream shuffled control had Search AUC 71.8983; its numerical advantage disappeared with independent shuffling. Each of the three online state variants used the network once in 990 decisions. These results do not establish a benefit from extra state features under predominantly random exploration.

### Direct controller diagnostics (30 runs per budget)

| Budget | Decisions | Network | Random | Network share |
|---:|---:|---:|---:|---:|
| 100 | 2,970 | 3 | 2,967 | 0.10% |
| 250 | 7,470 | 123 | 7,347 | 1.65% |
| 500 | 14,970 | 543 | 14,427 | 3.63% |

The diagnostic performance summaries match the original reported means and standard deviations at the displayed precision. This does not prove identical seed-level trajectories.

### Random fallback diagnostics (B = 500, pooled across three datasets)

| LLH | Selections | Random fallbacks | Rate |
|---|---:|---:|---:|
| H1 | 2,753 | 1,520 | 55.21% |
| H2 | 2,463 | 0 | 0.00% |
| H3 | 2,375 | 1,520 | 64.00% |
| H4 | 2,455 | 1,814 | 73.89% |
| H5 | 2,533 | 0 | 0.00% |
| H6 | 2,391 | 0 | 0.00% |
| Total | 14,970 | 4,854 | 32.42% |

Figures 9 and 10 show selected actions, not necessarily executed modifications. Random exploration and candidate fallback are different events. Internal substitutions count attempts and must not be treated as decision-level counts.

### Trained-state costs

Nine training jobs recorded 90,000 queries, with 30,000 per variant. Mean recorded training times were 465.20 s (full), 470.16 s (minimal) and 474.89 s (shuffled). Frozen evaluation performance has not been verified in the supplied summaries; no claim about its benefit is made here. The planned frozen evaluation comprises 9,000 further queries.

### Cost and transfer findings

At B = 100 on CIFAR-100, increasing beta from 0 to 0.10 reduces mean parameters by 61.6% and FLOPs by 63.3%, with a validation-accuracy loss of 2.3 percentage points. This supports the cost-aware objective under predominantly random selection. Larger budgets improve final performance but do not establish general superiority. Cross-task policy transfer shows no consistent advantage.

## Output files and provenance

| File | Purpose |
|---|---|
| `online_state/runs.csv` | Individual matched online runs |
| `online_state/summary.csv` | Count, mean and sample SD |
| `online_state/paired_tests.csv` | Paired Wilcoxon tests and four-test Holm correction |
| `controller/controller_per_run.csv` | Seed-level decision counts |
| `controller/controller_summary.csv` | Direct network/random selection counts |
| `controller/fallback_summary.csv` | Operator-specific fallback counts and rates |
| `controller/selected_executed.csv` | Selected-to-executed operator counts |
| `trained_state/evaluation_runs.csv` | Frozen search results, when available |
| `trained_state/training_costs.csv` | Policy training queries and time |
| `trained_state/policy_summary.csv` | Statistics across policy-level means |
| `trained_state/descriptive_search_summary.csv` | Descriptive search-level statistics |
| `trained_state/training_summary.csv` | Training cost summary |

Paths are relative to `results/reviewer_final/`. The summary CSVs with multiple header rows can be read using `pd.read_csv(path, header=[0,1], index_col=[0,1,2])` for the online/controller performance summary. Other summaries have different index widths. Use the original result files rather than rounded manuscript values for statistical analysis.

## Figure and table reproducibility

`evaluation.py` defines search metrics; `run_convergence.py`, `run_llh_behavior.py`, `plot_results.py` and the original experiment notebook provide experiment and plotting procedures. The original convergence plots show mean running-best validation accuracy and ±1 standard deviation across ten runs. The heuristic plots use selected-action records from `sarl_llh_behavior.csv`; Figure 9 groups evaluations into early (2–166), middle (167–333) and late (334–500) stages, and Figure 10 uses ten 50-evaluation intervals. Frequencies use total selections in each run and group as the denominator; initialization is excluded. The archived dataset-specific plotting cells should be used to verify exact grouping, zero-frequency handling and uncertainty calculations before release. Record the actual software versions, input files and figure-generation scripts with the released results; the archived heuristic plots identify Matplotlib 3.10.0. These diagnostics have separate provenance from the original figures.

---

# Output

Experiment outputs are stored under:

```text
results/final/
```

The directory can contain:

```text
checkpoints/
    Meta-trained DDQN policies

logs/
    Meta-training and search trajectories

raw/
    Individual experimental runs

summaries/
    Aggregated experimental results

statistics/
    Statistical-test outputs

figures/
    Publication figures
```

---

# Example Meta-Training

A policy can be meta-trained on a source classification task before transfer.

Conceptually:

```python
agent, summaries = meta_train(
    benchmark,
    config,
    episodes=100,
    episode_budget=100
)
```

The meta-training stage queries validation performance only.

A learned policy can subsequently be evaluated using frozen or fine-tuned transfer.

---

# Reproducibility and Fair Comparison

To support fair comparison:

1. Search methods operate under predefined architecture-query budgets.
2. Duplicate architectures are handled before benchmark evaluation where applicable.
3. Search decisions use validation performance rather than test performance.
4. Test accuracy is queried only for the final selected architecture.
5. Independent random seeds are used for repeated experiments.
6. Policy-training and target-search randomness are distinguished.
7. Meta-training cost is reported separately from online search cost.
8. Raw experimental results are retained for statistical analysis.

---

# Current Development Status

This repository contains the research implementation of SARL-HHNAS.

The reviewer revision includes completed online controls and controller/fallback diagnostics as reported in the supplied summaries. Frozen-policy performance remains unverified here. Numerical results from mock tests or pilot runs must not be treated as research measurements. The final manuscript and released files should be checked for consistency before publication.

Final experimental results should be taken from the released final result files and the associated research paper.

---

# Citation

## Citation

If you use this repository in your academic work, please cite the following paper:

```bibtex
@article{Abbas2026SARLHHNAS,
  author    = {Abbas, Alaa Khudhair and Abdulwahhab, Saba Alaa and
               Yassen, Esam Taha and Al-Khateeb, Belal},
  title     = {{SARL-HHNAS}: A State-Aware Reinforcement Learning
               Hyper-Heuristic for Cost-Efficient Neural Architecture Search},
  journal   = {Machine Learning and Knowledge Extraction},
  year      = {2026},
  volume    = {8},
  number    = {12},
  pages     = {453},
  publisher = {MDPI},
  doi       = {10.3390/make8120453},
  url       = {https://doi.org/10.3390/make8120453}
}
```

**Published paper:** [https://doi.org/10.3390/make8120453](https://doi.org/10.3390/make8120453)

---
# Research Scope

SARL-HHNAS is intended for research on:

- Neural Architecture Search
- Automated Machine Learning
- Reinforcement Learning
- Hyper-Heuristics
- Search Control
- Deep Classification
- Cost-Aware NAS
- Transferable Search Policies

The implementation is designed primarily for controlled benchmark experiments and research reproducibility.

---

# License

Please refer to the repository's `LICENSE` file for the terms governing use, modification, and redistribution of this source code.

NATS-Bench and any external datasets or software dependencies remain subject to their respective licenses and terms of use.

---

# Contact

For questions concerning the research implementation, experiments, or academic use of SARL-HHNAS, please use the repository's GitHub Issues section or contact the corresponding authors of the associated paper.
