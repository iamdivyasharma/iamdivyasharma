# Hi, I'm Divya Sharma

**Agentic AI · Multi-agent orchestration · LLM post-training · Evaluation · AI security · Blockchain fraud detection · M.Tech, IIT Mandi (Machine Learning)**

### 🚀 LLMs fine-tuned and agentic AI systems (multi-agent orchestrator, MCP + A2A) served on NVIDIA A100 GPUs

I build AI systems that are measured before they ship. About 3 years building LLM agents, enterprise RAG and ML models in industry.

**How I work: every project below has a results table from a real GPU run (NVIDIA A100, L4 and T4), a baseline it has to beat, significance tests, a failure analysis, and tests in CI. No number is estimated where it could be measured.**

### At a glance

| | Result | Project |
| --- | --- | --- |
| 🧮 | Fine-tuned **4B model beats a prompted 8B by 17 points** on financial reasoning | [llm-lifecycle-lab](https://github.com/iamdivyasharma/llm-lifecycle-lab) |
| 🤝 | **Agentic AI: an orchestrator routing 4 specialist agents over MCP + A2A**: 0.686 recall vs 0.657 for one agent; 0.762 with perfect routing | [support-agent-lab](https://github.com/iamdivyasharma/support-agent-lab) |
| 🔎 | LLM search loop lifts retrieval recall **0.56 → 0.66** (95% CI +0.07 to +0.13) | [support-agent-lab](https://github.com/iamdivyasharma/support-agent-lab) |
| ⛓️ | Illicit Bitcoin transaction detection: **94% precision** at a 5% analyst review budget; rolling retraining recovered F1 **0.02 → 0.32** after a fraud-pattern shift | [crypto-aml-agent](https://github.com/iamdivyasharma/crypto-aml-agent) |
| 🛡️ | Investigation agent trained with a code checker as reward: **22/50 → 50/50** reports pass | [crypto-aml-agent](https://github.com/iamdivyasharma/crypto-aml-agent) |
| ⚡ | Custom Triton kernel **9.4× faster** than PyTorch eager | [llm-lifecycle-lab](https://github.com/iamdivyasharma/llm-lifecycle-lab) |

---

## 1. FinReason: small models that beat large ones · [llm-lifecycle-lab](https://github.com/iamdivyasharma/llm-lifecycle-lab)

A verifiable RL environment for financial-report questions (FinQA). The grader runs the model's program, checks every number against the report, and was red-teamed against reward hacking. On top of it: 7 baselines from 0.6B to 8B, supervised fine-tuning, my own GRPO implementation, full fine-tuning vs LoRA vs QLoRA, and an out-of-distribution test on a second dataset (TAT-QA).

```mermaid
flowchart LR
    D["FinQA: 8,281 questions<br/>over earnings reports"] --> E["RL environment:<br/>model writes a program"]
    E --> V["Grader: runs the program,<br/>checks every number is in the report"]
    V --> B["7 baselines<br/>0.6B to 8B"]
    V --> S["LoRA SFT<br/>1.7B and 4B"]
    S --> G["GRPO<br/>reward = grader"]
    S --> M["Full vs LoRA<br/>vs QLoRA"]
    B & S & G & M --> T["FinQA test + TAT-QA<br/>out of distribution<br/>bootstrap CI + McNemar"]
```

- **Trained on an NVIDIA A100:** fine-tuning the 1.7B model took **17 minutes on an A100** (72 on an L4).
- **Fine-tuned Qwen3-1.7B: 26% → 56%**, tying a prompted Qwen3-8B; **fine-tuned 4B: 74%**, 17 points above it (p < 1e-34).
- **LoRA was as accurate as full fine-tuning** at 1/3.5 of the memory and a 70 MB file; QLoRA lost 3.6 points.
- **GRPO made each answer 12 points more reliable** but solved no question the model couldn't already solve in 8 tries.

![FinQA test accuracy: fine-tuned small models vs prompted larger ones](https://raw.githubusercontent.com/iamdivyasharma/llm-lifecycle-lab/main/results/finreason/figures/finqa_models.png)

<p>
<img src="https://raw.githubusercontent.com/iamdivyasharma/llm-lifecycle-lab/main/results/finreason/figures/grpo_sharpening.png" width="49%" alt="GRPO made each sample more reliable but solved no new questions">
<img src="https://raw.githubusercontent.com/iamdivyasharma/llm-lifecycle-lab/main/results/finreason/figures/tatqa_transfer.png" width="49%" alt="Out-of-distribution test on TAT-QA">
</p>

![Full fine-tuning vs LoRA vs QLoRA: accuracy, memory and file size](https://raw.githubusercontent.com/iamdivyasharma/llm-lifecycle-lab/main/results/finreason/figures/finetuning_methods.png)

## 2. Agentic AI: multi-agent orchestrator on MCP + A2A · [support-agent-lab](https://github.com/iamdivyasharma/support-agent-lab)

Retrieval for a banking support agent on τ³-bench (698 policy documents, 97 cases). Five retrievers scored on the benchmark's own labels, an LLM-driven search loop with an ablation of where its gain comes from, then a **multi-agent system: an MCP knowledge-base server, four specialist A2A agents and an orchestrator**, **served with vLLM on an NVIDIA A100 (40 GB)**.

```mermaid
flowchart LR
    C["Customer case"] --> O["Orchestrator<br/>LLM router"]
    O -- "A2A, in parallel" --> A1["Cards agent"]
    O --> A2["Personal accounts agent"]
    O --> A3["Business accounts agent"]
    O --> A4["Bank policies agent"]
    A1 & A2 & A3 & A4 -- "MCP tools" --> M[("MCP server<br/>698 policy documents")]
    O -- "merge + backfill" --> R["Reading list<br/>within 16k tokens"]
```

- **Dense retrieval: 2.3× BM25 recall**; hybrid search, reranking and query rewriting all made it worse.
- **LLM search loop: 0.56 → 0.66 recall.** The ablation showed ~85% of the gain comes from one decision: which product categories a case involves.
- **Orchestrator + 4 specialist agents: 0.686 vs 0.657 for one agent; 0.762 with perfect routing**, so routing is the lever. MCP and A2A results matched direct calls on every case.

<p>
<img src="https://raw.githubusercontent.com/iamdivyasharma/support-agent-lab/main/results/rag/figures/multiagent.png" width="49%" alt="Multi-agent system vs a single agent">
<img src="https://raw.githubusercontent.com/iamdivyasharma/support-agent-lab/main/results/rag/figures/search_loop_gain.png" width="49%" alt="Where the search loop's recall gain comes from">
</p>

![Five retrievers compared: dense retrieval beats BM25, hybrid and reranking](https://raw.githubusercontent.com/iamdivyasharma/support-agent-lab/main/results/rag/figures/retrievers.png)

## 3. Blockchain fraud detection (crypto AML) + an agentic investigation agent · [crypto-aml-agent](https://github.com/iamdivyasharma/crypto-aml-agent)

Anti-money-laundering on the Bitcoin transaction graph (Elliptic dataset): graph features (degree, PageRank, neighbour averages), XGBoost vs a graph neural network, a time-based split so the model is always tested on the future, SHAP reason codes, and drift diagnosis. Plus an **Ethereum on-chain module** that pulls ERC-20 transfers and approvals through JSON-RPC and turns them into wallet-behaviour features: fan-in/fan-out, pass-through funds, and the unlimited approvals that wallet drainers exploit. An LLM agent writes investigation reports with read-only tools; code checks every claim against the tool outputs, and that checker is also the training reward. Served with FastAPI in Docker.

```mermaid
flowchart LR
    BTC["Bitcoin transaction graph<br/>(Elliptic, 49 time steps)"] --> F["Graph features:<br/>degree, PageRank,<br/>neighbour averages"]
    ETH["Ethereum module:<br/>ERC-20 transfers and approvals<br/>via JSON-RPC"] --> W["Wallet-behaviour features<br/>(unlabelled, not yet in the model)"]
    F --> X["XGBoost risk score<br/>+ SHAP reasons"]
    X --> Q["Top 5% to review"]
    X --> DR["Drift check +<br/>rolling retraining"]
    Q --> A["Investigation agent<br/>read-only tools"]
    A --> C["Code checker: every number<br/>must match a tool output"]
    C --> API["Report via FastAPI<br/>in Docker"]
```

- **Illicit F1 0.79; 94% precision** when analysts review the top 5%.
- **Fraud patterns shifted mid-test, and the drift alarm and an anomaly detector both missed it.** Rolling retraining raised F1 after the shift from 0.02 to 0.32.
- **SFT + DPO took Qwen2.5-3B from 22/50 to 50/50** held-out reports (McNemar p < 0.0001), matching the 7B teacher at 1.4× its speed.

<p>
<img src="https://raw.githubusercontent.com/iamdivyasharma/crypto-aml-agent/main/results/figures/models.png" width="49%" alt="Model comparison on the temporal test set">
<img src="https://raw.githubusercontent.com/iamdivyasharma/crypto-aml-agent/main/results/figures/learning_loop.png" width="49%" alt="SFT + DPO with the code checker as reward">
</p>

![Illicit F1 by time step: trained once vs rolling retraining](https://raw.githubusercontent.com/iamdivyasharma/crypto-aml-agent/main/results/figures/drift.png)

## 4. GPU performance: a fused Triton kernel · [llm-lifecycle-lab](https://github.com/iamdivyasharma/llm-lifecycle-lab)

A fused RMSNorm kernel (forward and backward) written in Triton and benchmarked on a T4: **9.4× PyTorch eager, 1.14× torch.compile**, on par with Liger-Kernel.

![Triton RMSNorm bandwidth vs PyTorch, torch.compile and Liger-Kernel](https://raw.githubusercontent.com/iamdivyasharma/llm-lifecycle-lab/main/results/kernels/rmsnorm_bandwidth.png)

## 5. Decision science · [experimentation-lab](https://github.com/iamdivyasharma/experimentation-lab)

A/B testing and uplift targeting (Criteo, 14M users), demand forecasting with an honest backtest, and a causal study of the 2025 Manhattan congestion charge, in SQL (DuckDB) + Python.

- **Visits +27%** (CI +26% to +28%); the top 30% by uplift give 81% of incremental visits.
- **Forecast MAPE 6.8%**, 26% better than a naive forecast.
- **Congestion charge:** the simple design failed its placebo tests; the corrected one finds no clear effect (−1.8%, CI −3.7% to +0.2%).

Earlier experiments: [intent-qlora](https://github.com/iamdivyasharma/intent-qlora) (LoRA/QLoRA on Banking77) and [llm-sizing](https://github.com/iamdivyasharma/llm-sizing) (GPU memory calculator, within 90–94% of measured peak).

---

## AI security in my projects

| Risk | What I built | Where |
| --- | --- | --- |
| Reward hacking | Red-teamed the grader; every attack that worked became a regression test | FinReason |
| Invented facts | Code checks every number in an agent's report against tool outputs, in CI | crypto-aml-agent |
| Unsafe tool calls | MCP tools reject bad input with exact errors, never silent defaults (9 of 9 bad calls caught) | support-agent-lab |
| Too much agent power | Investigation agent tools are read-only | crypto-aml-agent |
| Trusting the evaluator | Audited my own checker, which was wrong in both directions | crypto-aml-agent |

## What the measurements taught me

- **Right-size the model to the task.** A fine-tuned 4B beat a prompted 8B by 17 points; for the investigation agent, 7B was the floor before training, and 12B gave no gain at 9× the time.
- **QLoRA is not automatically cheaper.** At 1.7B it saved 0.3 GB over LoRA and cost 3.6 points: activations, not weights, dominate memory at that size.
- **RL made the model more consistent, not more capable.** GRPO raised per-answer accuracy, but the bigger model was what raised the ceiling.
- **Test out of distribution.** On a second dataset the fine-tuned models looked broken (52.8% → 30.5%); the cause was thousands separators (73,260), not their reasoning.
- **Ask why a result works.** An ablation showed most of the search loop's gain came from one decision, pointing to a design with one LLM call instead of sixteen.
- **Credit the stage that did the work.** SFT took the 3B agent from 22/50 to 49/50; DPO added one more, which is not a measurable effect on 50 reports.
- **Monitor performance, not just inputs.** When crypto fraud patterns changed, input-drift alarms stayed quiet; only labelled performance showed the break.
- **Check the first answer.** The first congestion-charge estimate (−4.1%) failed its placebo tests.

## Tools I use

- **LLM training:** PyTorch · Hugging Face (Transformers, PEFT) · LoRA / QLoRA · SFT · GRPO · DPO · vLLM · Triton · torch.compile
- **Agentic AI & retrieval:** multi-agent orchestration · tool-using agents · MCP · A2A · LangChain / LangGraph · dense & hybrid retrieval · OpenAI API · Ollama
- **Blockchain & fraud:** Bitcoin transaction graphs · Ethereum JSON-RPC (eth_getLogs, ERC-20 events) · graph features & graph neural networks · drift monitoring
- **ML & analytics:** scikit-learn · XGBoost · SHAP · Isolation Forest · statsmodels · SQL (DuckDB)
- **GPUs:** **NVIDIA A100** · L4 · T4 · RTX 3050 for local models
- **Production:** FastAPI · Docker · GitHub Actions · Jenkins · AWS (ECR) · MLflow

## Contact

[LinkedIn](https://www.linkedin.com/in/divya-sharma-684344192/) · <divya24sharma07@gmail.com>
