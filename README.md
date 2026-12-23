# Weave: A Workflow Management System for Self-Improving LLM Agents

Suyang Ma, Yanling Xu, Haoyang Li, Minyang Hu, Xiongwei Han, Xiaofei Liao, Hai Jin, and Qinbin Li

## 📰 News

- 🎉 **Weave** has been accepted at **KDD 2027**.

## 🧵 What is Weave?

Some math problems can be solved by reasoning in plain text. Others are easier to solve with a short Python program. How can an agent choose between the two without designing a new workflow for every query?

**Weave** stores workflows in a shared graph. Each query retrieves a matching subgraph, and workflows that share the same steps can reuse the same nodes. Weave builds on [AFlow](https://github.com/FoundationAgents/AFlow).

<p align="center">
  <img src="assets/workflow-reuse.png" width="680" alt="Per-query synthesis, a universal workflow, and retrieval of two workflows from a shared graph in Weave">
</p>

## 🔍 Method Overview

**Online reuse.** Weave retrieves up to five workflows for a query. Among those within two percentage points of the best historical score, it selects the one with the lowest average latency. The scheduler uses the remaining workflow depth and the residency of agent prefixes in the KV cache to decide which ready nodes to run next.

**Offline evolution.** On validation examples, Weave prunes successful workflows to keep the steps needed for the answer. When a workflow fails, the optimizer proposes a revision. Weave admits the revision only if it improves the score on that example.

<p align="center">
  <img src="assets/workflow-evolution.png" width="760" alt="Online workflow retrieval and execution, followed by offline pruning or optimization and an update to the workflow library">
</p>

## 🚀 Quick Start

### Installation

Use Python 3.10 or later on Linux with an NVIDIA GPU. From the repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[serving]"
```

### Model and graph database

Start Neo4j with vector index support. We used Neo4j Enterprise 2025.05.0 with Cypher 5. The database user needs permission to create constraints and indexes.

Make sure you have access to `meta-llama/Llama-3.1-8B-Instruct`. Start the model server and the Agent Prefix Probe in one terminal.

```bash
weave-serve meta-llama/Llama-3.1-8B-Instruct --host 127.0.0.1 --port 8000
```

In a second terminal, activate the same environment and connect to Neo4j.

```bash
source .venv/bin/activate
export NEO4J_URI=bolt://127.0.0.1:7687
export NEO4J_USER=neo4j
read -rsp "Neo4j password: " NEO4J_PASSWORD
export NEO4J_PASSWORD
```

### Run M3ToolEval

Copy the `tasks/` directory from [AgentSquare](https://github.com/tsinghua-fib-lab/AgentSquare/tree/main/tasks/m3tooleval) into `data/datasets/M3ToolEval/`. Once Neo4j and the model server are running, run the [example](examples/m3tooleval.sh) from the repository root.

```bash
bash examples/m3tooleval.sh
```

The script initializes the workflow library, builds and calibrates it on 17 validation tasks, then evaluates **Weave** on 65 test tasks. It prints a JSON record for each test task and a final summary with accuracy and latency in seconds.

For **Weave-V**, append `--validator` to the command. To reuse an existing library and run only the test with validation enabled, use `weave evaluate M3ToolEval --validator`.

### Datasets

| Dataset | Files relative to `data/datasets/` | Initial operators | Metric |
| --- | --- | --- | --- |
| GSM8K | `gsm8k_{validate,test}.jsonl` | CoT | Accuracy |
| MATH | `math_{validate,test}.jsonl` | CoT, Programmer | Accuracy (Level 5) |
| DROP | `drop_{validate,test}.jsonl` | AnswerGenerate | Token F1 |
| 2WikiMultihopQA | `2WikiMultihop_{validate,test}.jsonl` | AnswerGenerate | Token F1 |
| Mind2Web | `Mind2Web/test_domain/*.json`, `Mind2Web/scores_all_data.pkl` | Custom | Step success averaged over tasks |
| M3ToolEval | `M3ToolEval/tasks/` | Custom | Task accuracy |

For benchmarks shared with [AFlow](https://github.com/FoundationAgents/AFlow#datasets) (GSM8K, MATH, and DROP), we use its released datasets and validation/test splits without modification. Download the datasets following AFlow's instructions and place them under `data/datasets/`.

The [benchmark adapters](benchmarks/) define the input fields and scoring rules. Each dataset has its own [operators and prompts](workspace/).

Benchmark-specific operators, candidate preprocessing, and tool interfaces are shared across the evaluated methods.

- **MATH** runs generated Python programs using Bubblewrap (`bwrap`), `/usr/bin/prlimit`, and `/usr/bin/python3`.
- **2WikiMultihopQA:** Download [data_ids_april7.zip](https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1) from the [April 7, 2021 release](https://github.com/Alab-NII/2wikimultihop#new-update-april-7-2021). We use a custom split of `train.json`. Load the records in file order and sample them with Python's `random.Random(42).sample(records, 1000)`. In `data/datasets/`, save the first 800 sampled records to `2WikiMultihop_test.jsonl` and the remaining 200 to `2WikiMultihop_validate.jsonl`, one JSON object per line.
- **Mind2Web:** Download [test.zip](https://huggingface.co/datasets/osunlp/Mind2Web/resolve/main/test.zip?download=true) and the [precomputed candidate scores](https://huggingface.co/datasets/osunlp/Mind2Web/resolve/main/scores_all_data.pkl?download=true) from [Mind2Web](https://github.com/OSU-NLP-Group/Mind2Web). Extract only the cross-domain split (`test_domain/`) using the password `mind2web`. Place `test_domain/` and `scores_all_data.pkl` under `data/datasets/Mind2Web/`. Weave automatically partitions the tasks into validation and test sets (182 and 730 tasks, respectively) using a fixed random seed of 42. The [candidate reranker](benchmarks/mind2web_preprocess.py) uses five-fold cross-fitting on validation tasks and is fitted on the full validation split for test inference.
- **M3ToolEval:** Copy the `tasks/` directory from [AgentSquare](https://github.com/tsinghua-fib-lab/AgentSquare/tree/main/tasks/m3tooleval) into `data/datasets/M3ToolEval/`. Weave splits the tasks within each category using a fixed random seed of 42, yielding 17 validation tasks and 65 test tasks. We adapt AgentSquare’s tool interfaces and interaction protocol, and implement additional category-specific tool-use strategies in our [operator template](workspace/M3ToolEval/workflows/template/).

## 📚 Citation

If you find Weave useful in your research, please consider citing our paper:

```bibtex
@inproceedings{ma2027weave,
  title     = {{Weave}: A Workflow Management System for Self-Improving {LLM} Agents},
  author    = {Ma, Suyang and Xu, Yanling and Li, Haoyang and Hu, Minyang and
               Han, Xiongwei and Liao, Xiaofei and Jin, Hai and Li, Qinbin},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  year      = {2027},
  doi       = {10.1145/3862868.3871253}
}
```

## 🙏 Acknowledgements

We sincerely thank the authors of [AFlow](https://github.com/FoundationAgents/AFlow) for open-sourcing their work. Parts of our code and workflow operators are adapted from AFlow.
