# LASeR: Towards Diversified and Generalizable Robot Design with Large Language Models

[![Conference](https://img.shields.io/badge/ICLR-2025-1f6feb.svg)](https://openreview.net/forum?id=7mlvOHL6qJ)
[![Paper](https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg)](https://openreview.net/forum?id=7mlvOHL6qJ)
[![Benchmark](https://img.shields.io/badge/Benchmark-EvoGym%20v1.0.0-2ea44f.svg)](https://evolutiongym.github.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official PyTorch & Evolution Gym implementation of the **ICLR 2025** paper:

> **LASeR: Towards Diversified and Generalizable Robot Design with Large Language Models**  
> Junru Song, Yang Yang\*, Huan Xiao, Wei Peng, Wen Yao\*, Feifei Wang  
> *International Conference on Learning Representations (ICLR), 2025*  
> [[OpenReview]](https://openreview.net/forum?id=7mlvOHL6qJ) [[PDF]](https://openreview.net/pdf?id=7mlvOHL6qJ) [[Supplementary Analyses]](supplementary%20materials/)

---

## Overview

<p align="center">
  <img src="assets/framework.png" alt="LASeR Framework and DiRect Mechanism" width="96%"/>
</p>

> **Figure 1:** **(a)** Overview of the bi-level **LASeR** co-design framework combining task-grounded LLM evolutionary search with inner-loop PPO policy learning. **(b)** Workflow of the **Diversity Reflection (DiRect)** mechanism for preventing population homogenization. **(c)** Real reflection trace where DiRect identifies functional substructures and modifies peripheral voxels to expand morphological diversity while improving fitness. *(Voxel color legend: **black** = rigid `1`, **gray** = soft `2`, **orange** = horizontal actuator `3`, **blue** = vertical actuator `4`, **white** = empty `0`.)*

**LASeR** (**L**arge Language Model-**A**ided Evolutionary **Se**arch for **R**obot Design Automation) integrates Large Language Models into a bi-level robot co-design framework:

1. **Task-Grounded LLM Search Operator (Section 3.2)**: Grounds morphological evolution in structured natural-language metadata (VSR kinematics, 2D mass-spring simulation physics, task objectives, and structural constraints), ascending elite design-fitness exemplars, and a target fitness ("just-ask") query.
2. **Diversity Reflection Mechanism — DiRect (Section 3.3)**: Probabilistically inspects candidate morphologies for voxel-level overlap against previously evaluated designs and instructs the LLM to reflect on critical functional substructures and apply targeted modifications ($\le 3$ voxels) that increase morphological diversity without compromising task performance.
3. **Inter-Task Knowledge Transfer & Zero-Shot Robot Proposals (Section 3.4)**: Leverages task metadata and prior elite morphologies from a source task (e.g., `Walker-v0`) to elicit inter-task reasoning and propose zero-shot designs for unseen target tasks (e.g., `BridgeWalker-v0`, `UpStepper-v0`, `Jumper-v0`), which can also serve as an informative population initialization.
4. **Inner-Loop Control Optimization (Section 3.5)**: Evaluates each unique morphology by training an MLP policy with Proximal Policy Optimization (PPO) in Evolution Gym.

---

## Experimental Highlights

### 1. Single-Task Robot Design Optimization & Morphological Diversity

<p align="center">
  <img src="assets/single_task_curves.png" alt="Maximal fitness curves on single-task optimization" width="100%"/>
</p>

> **Figure 2:** Maximal fitness curves over $1000$ evaluations across four representative locomotion and manipulation tasks (`Walker-v0`, `Carrier-v0`, `Pusher-v0`, and `Catcher-v0`; mean and standard deviation across 5 independent runs).

**Table 1: Morphological diversity of high-performing designs ($\ge 90\%$ global fitness quantile)** across 5 runs, reported as `mean (std)` where $\text{Diversity} = \bar{d}_{\text{edit}} + 0.1 \times K$ (`N/A` denotes fewer than two high-performing designs discovered across runs):

| Method | `Walker-v0` | `Carrier-v0` | `Pusher-v0` | `Catcher-v0` | Average Rank $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BO | N/A | 11.88 (2.77) | 13.68 (2.10) | **19.76 (1.10)** | 3.00 |
| SE | 5.24 (0.26) | 15.26 (1.52) | 7.26 (3.91) | 13.91 (2.27) | 3.25 |
| RoboGAN | N/A | 10.94 (N/A) | N/A | 18.27 (1.44) | 4.00 |
| LLM-Tuner | 11.60 (4.35) | 18.26 (6.00) | 14.17 (6.83) | 13.89 (7.32) | 2.50 |
| **LASeR (Ours)** | **23.09 (5.33)** | **20.87 (4.27)** | **20.91 (8.85)** | 8.07 (2.48) | **2.00** |

<p align="center">
  <img src="assets/evolved_robots.png" alt="Visualization of evolved high-performing designs on Pusher-v0" width="95%"/>
</p>

> **Figure 3 (Paper Fig. 16):** Randomly sampled high-performing robot morphologies on `Pusher-v0` across 5 runs, along with the total number of distinct high-performing designs discovered by each method (**LASeR: 203** vs. LLM-Tuner: 169, SE: 55, BO: 17).

---

### 2. Inter-Task Knowledge Transfer & Zero-Shot Robot Proposals

<p align="center">
  <img src="assets/knowledge_transfer.png" alt="Inter-task knowledge transfer and zero-shot performance" width="96%"/>
</p>

> **Figure 4 (Paper Fig. 3):** **(a)** Explicit inter-task reasoning transferring locomotion design principles from `Walker-v0` to `BridgeWalker-v0`. **(b)** Zero-shot fitness distributions of 10 LLM-proposed designs on `BridgeWalker-v0` and `UpStepper-v0` against random sampling and direct source elites. **(c-1, c-2)** Initializing evolutionary search with zero-shot transferred designs accelerates early-stage adaptation and improves final convergence.

---

### 3. Ablation Studies on DiRect, Task Metadata & LLM Backbone

<p align="center">
  <img src="assets/ablation_direct.png" alt="Ablation study on the DiRect mechanism" width="100%"/>
</p>

> **Figure 5 (Paper Fig. 4):** Ablation study of **DiRect** on maximal fitness curves across all four tasks. DiRect substantially expands morphological diversity without degrading peak task performance.

**Table 2: Ablation of DiRect on morphological diversity** (`mean (std)` across 5 runs):

| Variant | `Walker-v0` | `Carrier-v0` | `Pusher-v0` | `Catcher-v0` |
| :--- | :---: | :---: | :---: | :---: |
| **LASeR** | **23.09 (5.33)** | **20.87 (4.27)** | **20.91 (8.85)** | **8.07 (2.48)** |
| LASeR w/o DiRect | 16.96 (1.38) | 7.28 (1.13) | 10.50 (1.04) | 5.65 (1.11) |

<p align="center">
  <img src="assets/ablation_prompt_llm.png" alt="Ablation studies on task metadata, temperature, and LLM version" width="100%"/>
</p>

> **Figure 6 (Paper Fig. 5):** Sensitivity and ablation analyses on `Carrier-v0` for **(a)** task-related metadata prompts, **(b)** LLM sampling temperature ($T \in \{0.7, 1.0, 1.5\}$), and **(c)** LLM backbone (`GPT-4o-mini` vs. `GPT-3.5`).

---

## Repository Structure

```text
LASeR/
├── main.py                       # Main CLI for single-task evolution, 10x10 scalability & ablations
├── transfer.py                   # Inter-task knowledge transfer & zero-shot proposal CLI (Sec. 3.4, 4.2.2)
├── evaluate_metrics.py           # Maximal fitness curve, 90%-quantile Diversity & DiRect stats (Sec. 4.1, App. J)
├── visualize.py                  # Deterministic rollout verification, live viewer & GIF exporter
├── LLM/
│   ├── client.py                 # Resilient OpenAI-compatible API client with lazy init & retries
│   ├── tasks.py                  # Task metadata registry for all paper & EvoGym v1.0.0 environments
│   ├── prompts.py                # Prompt builders (Appendix A.1-A.4, Appendix H & Appendix K ablations)
│   ├── parser_llm.py             # <solution> morphology parser & connectivity/actuator validator
│   ├── vec2morph.py              # One-hot morphology encoding, voxel overlap & pairwise edit distance
│   └── run_llm.py                # Core LASeR + DiRect evolutionary search engine (Algorithm 1)
├── ppo/                          # PPO inner-loop policy training & argument configuration (Table 3)
├── utils/                        # Population structures, GA mutation & multiprocessing pool
├── externals/                    # Bundled lightweight a2c_ppo_acktr RL policy module (MIT License)
├── assets/                       # Paper framework diagrams & experimental figures
├── tests/                        # Unit & end-to-end integration tests
└── supplementary materials/      # Additional supplementary experimental analyses (Supp1 - Supp12)
```

---

## Installation

### 1. Install Evolution Gym v1.0.0

LASeR is built upon **Evolution Gym v1.0.0** ([Bhatia et al., NeurIPS 2021](https://evolutiongym.github.io/)):

```bash
# Download and install EvoGym v1.0.0 (recommended: Python 3.7 or 3.8 conda environment)
wget https://github.com/EvolutionGym/evogym/archive/refs/tags/1.0.0.zip -O evogym-1.0.0.zip
unzip evogym-1.0.0.zip && cd evogym-1.0.0

conda create -n laser python=3.8 -y
conda activate laser

# Install system OpenGL / CMake build dependencies on Ubuntu if needed:
# sudo apt-get install -y xorg-dev libglu1-mesa-dev cmake build-essential xvfb

pip install -r requirements.txt
python setup.py install
```

### 2. Install LASeR

Because LASeR bundles its PPO policy module (`externals/pytorch_a2c_ppo_acktr_gail`), you do **not** need to overwrite files inside `evogym/examples`—you can run LASeR directly from its own directory:

```bash
git clone https://github.com/WoodySJR/LASeR.git
cd LASeR
pip install -r requirements.txt
```

### 3. Configure LLM API Credentials

Export your OpenAI API key (and optional base URL if using an OpenAI-compatible proxy or local vLLM server):

```bash
export OPENAI_API_KEY="sk-..."
# Optional: custom OpenAI-compatible endpoint
# export OPENAI_BASE_URL="https://api.openai.com/v1"
```

---

## Running Experiments

### 1. Single-Task Robot Design Optimization (Section 4.2.1, Figure 2 & Table 1)

All default hyperparameters match **Appendix C (Table 3)** of the paper (`pop_size=25`, `structure_shape=(5, 5)`, `max_evaluations=1000`, `train_iters=1000`, `warm_start_gens=5`, `model=gpt-4o-mini`, `temperature=0.7`, `max_llm_attempts=200`, `direct_prob=0.4`, `similarity_threshold=20`):

```bash
# Run single-task evolution on any benchmark task:
python main.py --tasks Carrier-v0 --seed 0
python main.py --tasks Walker-v0 --seed 0
python main.py --tasks Pusher-v0 --seed 0
python main.py --tasks Catcher-v0 --seed 0
```

You can also adjust `--num-cores` (number of parallel PPO robot evaluations per generation, default `25`) and `--num-processes` (vectorized environments per PPO worker, default `4`) to match your CPU core count.

To resume an interrupted run from generation `G`:

```bash
python main.py --tasks Carrier-v0 --experiment-name <EXP_NAME> --resume-gen <G>
```

---

### 2. Scalability to Larger Design Spaces: $10 \times 10$ VSRs (Appendix G, Figure 14)

When `--structure-shape 10 10` is specified, LASeR automatically scales the prompt matrix dimensions, empty-voxel budget ($40\%$ of grid = $40$), output token budget ($\ge 4096$), and DiRect similarity threshold ($80\%$ of grid = $80$ identical voxels):

```bash
python main.py --tasks Walker-v0 --structure-shape 10 10 --seed 0
```

---

### 3. Inter-Task Knowledge Transfer & Zero-Shot Robot Proposals (Section 3.4, 4.2.2 & Appendix M)

**Step 1 — Generate (and optionally evaluate) zero-shot robot designs from a source task (`Walker-v0` $\to$ `BridgeWalker-v0` / `UpStepper-v0` / `Jumper-v0`):**

```bash
python transfer.py \
    --source-task Walker-v0 \
    --source-exp saved_data/<WALKER_EXP_NAME> \
    --target-task BridgeWalker-v0 \
    --num-proposals 10 \
    --out-dir saved_transfer/walker_to_bridgewalker \
    --evaluate --compare-baselines
```

This saves:
- `0.npy ... 9.npy` & `0.npz ... 9.npz`: validated, distinct zero-shot morphologies;
- `transfer_reasoning.txt`: the LLM's inter-task correlation analysis and transferable design principles (Figure 3a & Figure 20b);
- `transfer_meta.json`: metadata and optional zero-shot PPO evaluation scores against random sampling and direct source elites (Figure 3b & Figure 20a).

**Step 2 — Initialize evolutionary search on the target task with the zero-shot proposals (Figure 3c):**

```bash
python main.py \
    --tasks BridgeWalker-v0 \
    --init-dir saved_transfer/walker_to_bridgewalker \
    --seed 0
```

---

### 4. Ablation Studies & Interpretability Mode (Section 4.3 & Appendices E, H, K, L)

Every ablation reported in the paper is directly supported via CLI flags:

```bash
# Section 4.3.1 (Table 2 & Figure 4): LASeR w/o DiRect
python main.py --tasks Carrier-v0 --no-direct --seed 0

# Section 4.3.2 (Figure 5a): LASeR w/o task-related metadata
python main.py --tasks Carrier-v0 --no-task-metadata --seed 0

# Section 4.3.3 (Figure 5b-c): LLM temperature & model version ablations
python main.py --tasks Carrier-v0 --temperature 1.0 --seed 0
python main.py --tasks Carrier-v0 --temperature 1.5 --seed 0
python main.py --tasks Carrier-v0 --model gpt-3.5-turbo --seed 0

# Appendix E: Replace DiRect with stochastic voxel mutation (rate = 0.1)
python main.py --tasks Carrier-v0 --direct-mode random --seed 0

# Appendix H (Figure 15): Explicit LLM design reasoning / interpretability mode
python main.py --tasks Catcher-v0 --explain --seed 0

# Appendix K (Figure 18): Finer-grained prompt component ablations
python main.py --tasks Walker-v0 --no-env-desc --seed 0     # (a) w/o simulation description
python main.py --tasks Walker-v0 --no-task-desc --seed 0    # (b) w/o task description
python main.py --tasks Walker-v0 --no-just-ask --seed 0     # (c) w/o target fitness ("just-ask")
python main.py --tasks Walker-v0 --no-ordering --seed 0     # (d) w/o ascending fitness ordering

# Appendix L (Figure 19): DiRect similarity threshold sensitivity (s in {15, 18, 20, 23})
python main.py --tasks Walker-v0 --similarity-threshold 18 --seed 0
```

---

## Evaluation Metrics & Visualization

### Compute Maximal Fitness Curves & Morphological Diversity (Section 4.1 & Appendix J)

As defined in Section 4.1 and Appendix J, high-performing designs are those exceeding the $90\%$ fitness quantile across evaluated designs, and morphological diversity combines mean pairwise edit distance $\bar{d}_{\text{edit}}$ with the count of distinct high-performing designs $K$:

$$\text{Diversity} = \bar{d}_{\text{edit}} + 0.1 \times K$$

```bash
# Evaluate one or multiple seeds of LASeR
python evaluate_metrics.py --exp-dirs saved_data/Carrier-v0_LASeR_seed0

# Cross-method benchmark evaluation using a shared global 90% fitness quantile (Table 1)
python evaluate_metrics.py \
    --method LASeR=saved_data/laser_s0,saved_data/laser_s1 \
    --method Baseline=saved_data/base_s0,saved_data/base_s1 \
    --quantile 0.90 \
    --out-json benchmark_metrics.json
```

### Rollout Verification & GIF Export

```bash
# Headless deterministic rollout check of the best discovered robot
python visualize.py --exp-dir saved_data/<EXP_NAME> --no-render

# Export an animated GIF on a headless Linux server (requires xvfb)
xvfb-run -a python visualize.py --exp-dir saved_data/<EXP_NAME> --out-gif best_robot.gif
```

---

## Output Directory Layout

Each run creates `saved_data/<experiment_name>/` (fully compatible with EvoGym's native `visualize.py`):

- `metadata.txt` & `metadata.json`: experiment and hyperparameter configuration;
- `history.jsonl`: chronological log of every unique evaluated morphology, its generation, origin (`random_init`, `zero_shot`, `ga_warmstart`, `llm`, `llm_direct`, `ga_fallback`), and fitness;
- `summary.json`: final best fitness and best morphology upon completion;
- `generation_<g>/structure/<label>.npz`: morphology and voxel connectivity arrays;
- `generation_<g>/controller/robot_<label>_controller.pt`: trained PPO policy and observation normalizer;
- `generation_<g>/output.txt`: descending fitness ranking for generation `g`;
- `generation_<g>/attempts.txt`, `stats.json`, `direct_log.jsonl`, `before_modify/`, `after_modify/`: LLM query statistics and pre-/post-DiRect morphologies & reasoning transcripts.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you find LASeR useful in your research, please cite our ICLR 2025 paper:

```bibtex
@inproceedings{song2025laser,
  title     = {{LASeR}: Towards Diversified and Generalizable Robot Design with Large Language Models},
  author    = {Song, Junru and Yang, Yang and Xiao, Huan and Peng, Wei and Yao, Wen and Wang, Feifei},
  booktitle = {The Thirteenth International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://openreview.net/forum?id=7mlvOHL6qJ}
}
```
