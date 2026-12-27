<div align="center">
  <a href="https://yuyangsunshine.github.io/BioPro-Project/">
    <img src="https://img.shields.io/badge/🌟_Part_of-BioProSuite_Series-0052cc?style=for-the-badge&logo=google-chrome&logoColor=white" alt="BioProSuite Series"/>
  </a>
</div>
<br>

<div align="center">
  <h1>BioProAgent: Neuro-Symbolic Grounding for Constrained Scientific Planning</h1>

  [![ACL 2026 Oral](https://img.shields.io/badge/ACL_2026-Oral-B31B1B.svg?style=flat-square&logo=arXiv&logoColor=white)](https://arxiv.org/abs/2603.00876)
  [![Webpage](https://img.shields.io/badge/Project-BioProSuite-blue.svg?style=flat-square)](https://yuyangsunshine.github.io/BioPro-Project/)
  [![Platform](https://img.shields.io/badge/Live_Demo-AI4S_LAB-success.svg?style=flat-square)](https://ai4slab.pkusz.edu.cn/)
  [![BioProBench](https://img.shields.io/badge/Benchmark-BioProBench_(ICML_'26)-FFD210.svg?style=flat-square&logo=HuggingFace&logoColor=black)](https://github.com/YuyangSunshine/bioprobench)
  [![CI](https://github.com/YuyangSunshine/bioproagent/actions/workflows/ci.yml/badge.svg)](https://github.com/YuyangSunshine/bioproagent/actions/workflows/ci.yml)
  [![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg?style=flat-square)](./LICENSE.md)
</div>

> **🎉 News**
> * **[2026-12]** 🚀 **`v0.2.0` Engineering Upgrade:** Streamlined cross-platform dependencies, added one-command benchmark CLI (`bioproagent-bench`), DAG & physical auto-repair verifier, built-in gold-protocol lexical retriever, and native [**`bioprobench-mcp`**](https://github.com/YuyangSunshine/bioprobench) integration!
> * **[2026-04-21]** 💻 Official implementation and public evaluation subsets (`Subset A–D`) released!
> * **[2026-04-05]** 🏆 **Accepted to ACL 2026 (Oral)**!
> * **[2026-03-18]** 🧪 **Live Deployment:** BioProAgent is deployed on the [AI4S LAB Automated Wet-Lab Platform](https://ai4slab.pkusz.edu.cn/).
> * **[2026-02]** 🏆 Accepted to the [ICLR 2026 LLA Workshop](https://lifelongagent.github.io/).

---

## 📖 Table of Contents
- [Overview](#-overview)
- [Installation](#-installation)
- [API Configuration](#-api-configuration)
- [Quick Start (Interactive & CLI)](#-quick-start-interactive--cli)
- [Reproducible Benchmark & Ablation Runner](#-reproducible-benchmark--ablation-runner)
- [Neuro-Symbolic Architecture & BioProBench Integration](#-neuro-symbolic-architecture--bioprobench-integration)
- [Customizing for Your Own Wet-Lab Stack](#-customizing-for-your-own-wet-lab-stack)
- [The BioProSuite Ecosystem](#-the-bioprosuite-ecosystem)
- [Citation](#-citation)

---

## 🔬 Overview

Large Language Models (LLMs) exhibit strong high-level scientific reasoning, yet struggle to bridge the gap to **irreversible physical execution in automated wet-labs**, where a single probabilistic hallucination (e.g., vessel overflow, incompatible reagents, or invalid device topology) can cause equipment damage or experimental failure.

<div align="center">
  <img src="https://github.com/user-attachments/assets/c367bc0b-1b3f-4a9f-afb3-3c463e8b655c" alt="BioProAgent Motivation" width="420"/>
</div>

**BioProAgent** is a training-free **neuro-symbolic planning framework** that anchors probabilistic LLM planning inside a deterministic **Finite State Machine ($\text{FSM} = \langle \mathcal{S}, \Sigma, \mathcal{A}, \Delta, \pi_\theta \rangle$)**, enforcing a strict **"Design – Verify – Rectify" (DVR)** safety loop before physical execution.

### ✨ Key Contributions
* **State-Augmented Deterministic Control:** A top-down priority transition matrix ($\Delta$) over boolean verification signals ($\Sigma$) guarantees that every scientific draft and hardware workflow passes hierarchical checks ($K_s$ and $K_p$) before advancing.
* **Semantic Symbol Grounding ($\Phi(M_{\text{work}})$):** Decouples high-dimensional hardware schemas and long SOPs into lightweight symbolic pointers (`$draft`, `$knowledge`, `$aligned_protocol`, `$machine_code`), reducing context token consumption by **~6×** while preserving **100% resource consistency**.
* **Trustworthy Autonomy & Self-Correction:** Evaluated across `ProAgent-Subset A–D` and extended [**BioProBench**](https://github.com/YuyangSunshine/bioprobench), BioProAgent achieves **95.6% physical compliance** (vs. 21.0% for ReAct) and an **88.7% error-recovery rate** (vs. 0% for standard baselines).

<div align="center">
  <img src="https://github.com/user-attachments/assets/aac1cfbf-d277-4f92-9b19-0b9ffb0eda71" alt="BioProAgent Architecture" width="900"/>
</div>

<br>

<div align="center">
  <img src="https://github.com/user-attachments/assets/b2cec41e-5e0f-4128-ba98-2bf938d2d672" alt="BioProAgent Memory and Symbolic Grounding" width="860"/>
</div>

---

## ⚙️ Installation

BioProAgent is API-first and lightweight—no local GPU or heavy CUDA dependencies are required.

```bash
git clone https://github.com/YuyangSunshine/bioproagent.git
cd bioproagent

# Recommended: Python 3.10+
pip install -r requirements.txt
# Or install as an editable CLI package (`bioproagent` & `bioproagent-bench`):
pip install -e .
```

*(Optional)* Install persistent cross-session memory (`mem0ai`):
```bash
pip install -e ".[memory]"
```

---

## 🔑 API Configuration

BioProAgent works with **any OpenAI-compatible endpoint** (OpenAI, DeepSeek, Qwen/DashScope, Anthropic/Gemini gateways, local vLLM, or SGLang).

Either export standard environment variables (`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL_NAME`) or copy the template:

```bash
cp data/keys.env.example data/keys.env
```

Edit `data/keys.env` *(git-ignored by default so your keys stay safe)*:
```ini
MODEL_NAME=gpt-4o-mini
MODEL_API_KEY=sk-...
MODEL_BASE_URL=https://api.openai.com/v1
MODEL_TEMPERATURE=0
MODEL_MAX_TOKENS=8000

# Optional role-specific model overrides (default to MODEL_NAME when empty):
FAST_MODEL_NAME=
QUALITY_MODEL_NAME=
```

---

## 🚀 Quick Start (Interactive & CLI)

### 1. Interactive Terminal Session
```bash
python main.py
# Or via installed CLI:
bioproagent
```
Interactive commands: `show_state` (inspect FSM state & `$M_work` keys), `clear` (reset session), `quit` / `exit`.

### 2. Single-Shot Non-Interactive Planning
```bash
python main.py --query "Design an automated PCR amplification and magnetic-bead cleanup workflow"
```

### 3. Programmatic Python API
```python
from main_evaluate import ProAgent

agent = ProAgent(eval_mode=False)
state = agent._create_session()
response = agent.process_query("Design a plasmid miniprep and restriction digest protocol", state)
print(response)
```

---

## 📊 Reproducible Benchmark & Ablation Runner

We ship four public evaluation subsets under `data/benchmarks/` (`ProAgent-SubsetA.json` through `ProAgent-SubsetD.json`), along with both **`ProAgent`** (neuro-symbolic FSM) and **`ReActAgent`** (`src/baselines/react_agent.py`):

* **Subset A:** End-to-end scientific SOP synthesis & $K_s$ verification from high-level research intents.
* **Subset B:** Protocol-to-automation hardware alignment & `<exp_flow>` machine-code generation (`DESIGN_CODE`).
* **Subset C:** Constrained multi-step planning under hybrid `[AUTO]` / `[EXTERNAL]` / `[MANUAL]` device availability.
* **Subset D:** Fault-injected machine-code error diagnosis and autonomous self-rectification (`RECTIFY_CODE`).

Run reproducible evaluations and ablations with a single command:

```bash
# Evaluate BioProAgent on Subset B (first 5 samples)
python run_benchmark.py --subset B --agent proagent --limit 5

# Compare against the ReAct baseline on fault-recovery Subset D
python run_benchmark.py --subset D --agent react --limit 5

# Run architectural ablations (no_rag | no_reflect | no_clarify)
python run_benchmark.py --subset A --agent proagent --ablation no_reflect --limit 5
```

Structured JSON reports (with `kp_physical_compliance_rate`, `ks_wetlab_safety_rate`, token usage, and per-sample trajectories) are saved automatically to `outputs/evaluation/`.

---

## 🧠 Neuro-Symbolic Architecture & BioProBench Integration

### 1. Hierarchical Dual-Layer Verification ($K_s + K_p$)
Located in [`src/capabilities/verification/engine.py`](./src/capabilities/verification/engine.py):
* **Layer-1 Scientific & Wet-Lab Safety Verifier ($K_s$, `reflect_on_protocol`)**: Combines deterministic wet-lab checks from [**`bioprobench`**](https://github.com/YuyangSunshine/bioprobench) (vessel volume overflow, heat-labile enzyme denaturation, missing centrifugation duration, bleach+acid hazards, and post-inoculation autoclaving conflicts) with LLM scientific control review.
* **Layer-2 Symbolic Hardware & DAG Verifier ($K_p$, `validate_machine_code` & `fix_machine_code`)**: Validates `<exp_flow>` JSON schema, instrument/consumable `resourceId` bindings, **directed acyclic graph (DAG) topology** (dangling edges, self-loops, 3-color DFS cycle detection), and physical parameter bounds, paired with deterministic structural auto-repair.

### 2. FSM Runtime Tools (`src/tools/tool_definitions.py`)
| Cognitive Phase | FSM States | Bound Tools |
| :--- | :--- | :--- |
| **Intent & Memory** | `INIT`, `CHATTING`, `CLARIFY_INTENT` | `chat_response`, `clarify_experiment_scope`, `ask_user_confirmation`, `add_memory` |
| **Design** | `DESIGN_DRAFT`, `DESIGN_CODE` | `retrieve_knowledge`, `generate_scientific_draft`, `align_draft_to_automation`, `generate_machine_code` |
| **Verify** | `VERIFY_DRAFT` (+ inline $K_p$) | `reflect_on_protocol` ($\sigma_{\text{sci}}$), `validate_machine_code` ($\sigma_{\text{phys}}$) |
| **Rectify** | `RECTIFY_DRAFT`, `RECTIFY_CODE` | `modify_protocol`, `fix_machine_code` |

### 3. Model Context Protocol (MCP) Integration
This repository includes a pre-configured [`.mcp.json`](./.mcp.json) mounting `bioprobench-mcp`, allowing **Claude Code, Cursor, and OpenAI Codex** agents working inside `bioproagent` to call BioProBench's deterministic protocol verifier and benchmark evaluators natively.

---

## 🛠️ Customizing for Your Own Wet-Lab Stack

To connect BioProAgent to your laboratory's private liquid handlers, robotic arms, or LIMS *(proprietary 22-device production limits from AI4S LAB are omitted in the public shell for hardware safety/IP protection)*:

1. **Device & Consumable Inventory:** Populate `data/registry/instruments_en.json`, `data/registry/consumables_en.json`, and `VALID_INSTRUMENT_IDS` in `config/settings.py`.
2. **Retrieval Connectors:** Plug your private FAISS/Qdrant index into `src/capabilities/retrieval/knowledge_sources.py` (by default, `ExampleRetriever` searches the built-in curated protocols in `ProAgent-SubsetA.json`, and setting `BIOPROAGENT_LIVE_PUBMED=1` enables live NCBI PubMed abstract lookups).
3. **Hardware Mapping & Vendor Rules:** Extend `src/capabilities/automation/parameter_builder.py` and `RuleEngine.check()` in `src/capabilities/verification/engine.py`.

---

## 🔗 The BioProSuite Ecosystem

**BioProAgent** is the physical planning & execution engine of **BioProSuite**, paired with our foundational benchmark **BioProBench**:
* 🌐 **Project Homepage:** [https://yuyangsunshine.github.io/BioPro-Project/](https://yuyangsunshine.github.io/BioPro-Project/)
* 💻 **BioProBench GitHub & SDK (`pip install bioprobench`):** [https://github.com/YuyangSunshine/bioprobench](https://github.com/YuyangSunshine/bioprobench)
* 🤗 **BioProBench Dataset & Corpus (523k+ instances, HF Viewer enabled):** [https://huggingface.co/datasets/BioProBench/BioProBench](https://huggingface.co/datasets/BioProBench/BioProBench)

---

## 📝 Citation

If you find **BioProAgent**, **BioProBench**, or the **BioProSuite** framework useful in your research, please cite:

```bibtex
@inproceedings{liu2026bioproagent,
  title={BioProAgent: Neuro-Symbolic Grounding for Constrained Scientific Planning},
  author={Liu, Yuyang and Wang, Jingya and Lv, Liuzhenghao and Tian, Yonghong},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL Oral)},
  year={2026}
}

@inproceedings{liu2026bioprobench,
  title={BioProBench: A Corpus and Benchmark for Biological Protocol Reasoning in Autonomous Science},
  author={Liu, Yuyang and Lv, Liuzhenghao and Zhang, Xiancheng and Wang, Jingya and Yuan, Li and Tian, Yonghong},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026}
}
```
