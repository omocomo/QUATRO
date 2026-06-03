# QUATRO: Query-Adaptive Trust Region Policy Optimization for LLM Fine-Tuning

Official implementation of **QUATRO**, a query-adaptive trust-region optimization method for reinforcement learning fine-tuning of large language models.

This repository is built on top of the [verl](https://github.com/volcengine/verl) framework. The overall training pipeline and project structure remain largely unchanged, while QUATRO-specific components are integrated into the PPO/GRPO training workflow.

---

## Overview

GRPO-style reinforcement learning methods for LLM fine-tuning rely on heuristic trust-region approximations, such as clipping and group-wise normalization, which can lead to brittle optimization under policy staleness and aggressive learning rates.

QUATRO (**Qu**ery-**A**daptive **T**rust-**R**egion Policy **O**ptimization) replaces these heuristics with a principled prompt-wise trust-region formulation. By solving a dual optimization problem for each query, QUATRO constructs adaptive policy update weights that provide explicit control over policy updates and stable optimization dynamics.

On mathematical reasoning benchmarks, QUATRO consistently improves Pass@k performance, remains robust under policy staleness, and maintains well-controlled entropy throughout training.

## Main Contributions

- Query-adaptive trust-region optimization through prompt-wise dual variables.
- A principled alternative to heuristic clipping-based policy updates.
- Improved Pass@k performance, especially at larger sampling budgets.
- Stable optimization under policy staleness and aggressive learning rates.
- Better entropy control, avoiding premature entropy collapse.

For more details, please refer to our paper.

---

## QUATRO Implementation

QUATRO extends the verl RL training framework with query-adaptive trust-region optimization. The implementation consists of three main components:

1. **Prompt-wise dual optimization** for adaptive trust-region coefficients.
2. **QUATRO advantage estimation** using query-specific dual variables.
3. **QUATRO policy optimization** with sequence-level importance weighting.

The key implementation files are summarized below.

### 1. Prompt-wise Dual Optimization

**File:** `verl/trainer/ppo/ray_trainer.py`

Main components:

- `compute_prompt_wise_lambda_and_logratios`
- Prompt-wise dual variable optimization
- Computation of adaptive trust-region coefficients (`λ_q`, `μ_q`)
- Integration of QUATRO into the RL training pipeline

---

### 2. QUATRO Advantage Estimation

**File:** `verl/trainer/ppo/core_algos.py`

Main component:

- `compute_advantage_quatro`
- Computes query-adaptive advantages using prompt-specific dual variables and trust-region coefficients (`λ_q`, `μ_q`).

---

### 3. QUATRO Policy Loss

**File:** `verl/trainer/ppo/core_algos.py`

Main component:

- `compute_policy_loss_quatro`
- Implements sequence-level policy optimization using QUATRO advantages.

---

To quickly locate all QUATRO-related code, search for:

```python
# QUATRO Modification
```

throughout the repository.

## Installation

Follow the original verl installation instructions.

```bash
git clone <repo_url>
cd QUATRO

pip install -e .
```

---

## Training

Example training scripts are located in:

```text
examples/quatro_trainer/
```

Main training script:

```text
examples/quatro_trainer/run_qwen2_5-1_5b_math_quatro.sh
```

Run training:

```bash
bash examples/quatro_trainer/run_qwen2_5-1_5b_math_quatro.sh
```

---

## Evaluation

Evaluation scripts:

```text
examples/quatro_trainer/eval.sh
```

```text
verl/trainer/eval.py
```

Run evaluation:

```bash
bash examples/quatro_trainer/eval.sh
```

---

## Experimental Settings

Example configuration:

- Model: Qwen2.5-Math-1.5B
- Dataset: MATH
- Evaluation:
  - AIME24
  - AIME25
  - AMC23
  - MATH500
  - MinervaMath
  - OlympiadBench

---

## Repository Structure

```text
examples/
└── quatro_trainer/
    ├── run_qwen2_5-1_5b_math_quatro.sh
    ├── run_qwen2_5-1_5b_math_baseline.sh
    └── eval.sh

verl/
└── trainer/
    ├── eval.py
    └── ppo/
        ├── ray_trainer.py
        └── core_algos.py
```

---

## Acknowledgements

This project is built upon the excellent [verl](https://github.com/volcengine/verl) framework.

We thank the verl authors for providing a scalable and modular RL training framework for large language models.

---

## Citation

```bibtex
@inproceedings{quatro2026,
  title={QUATRO: Query-Adaptive Trust Region Policy Optimization for LLM Fine-tuning},
  author={Doyeon Lee, Eunyi Lyou, Hyunsoo Cho, Soo Kyung Kim, Joonseok Lee, Jaemoo Choi},
  booktitle={Proceedings of the International Conference on Machine Learning (ICML)},
  year={2026}
}
```