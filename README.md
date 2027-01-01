# Hi, I'm Divya Sharma

**Data Scientist | LLMs & Generative AI | RAG & Agentic Systems**

~3 years building LLM agents, enterprise RAG and ML models in industry · M.Tech, IIT Mandi (Machine Learning).
Recent work: LLM post-training (SFT, GRPO, DPO) with code-verified rewards, full fine-tuning vs LoRA vs QLoRA, RL environments and graders that resist reward hacking, LLM-driven retrieval, a custom Triton kernel, and evaluation with paired significance tests and out-of-distribution checks, all measured on real GPUs.

**How I work:** every project here has a results table from a real run, the hardware it ran on, a failure analysis, and tests in CI. No number is estimated where it could be measured.

## Featured projects

### Applied AI: agents, retrieval, evaluation

| Project | What it shows | Key results (measured) |
| --- | --- | --- |
| [support-agent-lab](https://github.com/iamdivyasharma/support-agent-lab) | Retrieval for a banking support agent on τ³-bench (698 policy documents, 97 cases): five retrievers scored on the benchmark's own document labels, then an LLM-driven search loop, an ablation of where its gain comes from, and a **multi-agent system: an MCP knowledge-base server, four specialist A2A agents and an orchestrator** | Dense retrieval 2.3× BM25 recall; hybrid, reranking and query rewriting all hurt · **LLM search loop + dense backfill: recall 0.56 → 0.66 (+0.10, 95% CI +0.07 to +0.13)** · ablation: the LLM's choice of product categories carries ~85% of the gain · **multi-agent with an LLM router: 0.686 vs 0.657 for one agent; with perfect routing 0.762**, so routing is the lever |
| [crypto-aml-agent](https://github.com/iamdivyasharma/crypto-aml-agent) | Illicit Bitcoin transaction detection (XGBoost vs a graph neural network, temporal split, SHAP reason codes, drift diagnosis), plus an LLM investigation agent whose every claim is checked by code, trained with that checker as the reward | Illicit F1 0.79 · 94% precision at a 5% review budget · **SFT + DPO: Qwen2.5-3B passes 22/50 → 50/50 held-out reports** (McNemar p < 0.0001), matching the 7B teacher at 1.4× its speed |
| [experimentation-lab](https://github.com/iamdivyasharma/experimentation-lab) | Decision science on real public data: A/B test readout and uplift targeting (Criteo, 14M users), 7-day demand forecasting with an honest backtest, and a causal study of the 2025 Manhattan congestion charge (NYC taxi trips), all in SQL (DuckDB) + Python, plus a casebook of analytical mistakes | Visits +27% (CI +26% to +28%) · top 30% by uplift = 81% of incremental visits · forecast MAPE 6.8%, 26% better than naive · congestion charge: plain DiD failed its placebos; corrected design finds no clear effect (-1.8%, CI -3.7% to +0.2%) |

### LLM training and efficiency

| Project | What it shows | Key results (measured) |
| --- | --- | --- |
| [llm-lifecycle-lab](https://github.com/iamdivyasharma/llm-lifecycle-lab) | **FinReason:** a verifiable RL environment for financial-report reasoning (FinQA), a red-teamed grader, 7 baselines from 0.6B to 8B, SFT, own GRPO implementation, full fine-tuning vs LoRA vs QLoRA, a 4B student, and an out-of-distribution test on TAT-QA. Plus a fused RMSNorm kernel in Triton | **Fine-tuned Qwen3-1.7B: 26% → 56%, tying a prompted Qwen3-8B; fine-tuned 4B: 74%, +17 over the 8B** (p < 1e-34) · LoRA as accurate as full fine-tuning at 1/3.5 the memory; QLoRA −3.6 points · GRPO: each sampled answer 12 points more accurate, no new questions solved · **Triton RMSNorm: 9.4× PyTorch eager, 1.14× torch.compile** |

![FinQA test accuracy: fine-tuned small models vs prompted larger ones](https://raw.githubusercontent.com/iamdivyasharma/llm-lifecycle-lab/main/results/finreason/figures/finqa_models.png)

Earlier experiments: [intent-qlora](https://github.com/iamdivyasharma/intent-qlora) (LoRA/QLoRA on Banking77) and [llm-sizing](https://github.com/iamdivyasharma/llm-sizing) (GPU memory calculator, within 90–94% of measured peak).

## What the measurements taught me

- **Right-size the model to the task.** For the investigation agent, 7B was the floor: 3B was 3.5× faster but failed 85% of reports; a 12B model gave no quality gain on a 6 GB GPU and ran about 9× slower.
- **QLoRA is not automatically cheaper.** At 1.7B parameters it saved 0.3 GB over 16-bit LoRA and cost 3.6 points of accuracy: activations, not weights, dominate memory at this size. LoRA matched full fine-tuning at 1/3.5 of the memory and a 70 MB file instead of 3.4 GB.
- **A small model trained on the task can beat a large prompted one.** A fine-tuned 4B beat a prompted 8B by 17 points on financial reasoning; a fine-tuned 1.7B tied it.
- **RL made the model more consistent, not more capable.** GRPO made each sampled answer 12 points more accurate but solved no question the model could not already solve in 8 tries; the bigger 4B student was what raised the ceiling.
- **Test out of distribution.** On a second dataset the fine-tuned models looked broken (52.8% → 30.5%); the cause was thousands separators (73,260) they had never seen, not their reasoning. Without that check, a model that breaks on commas in numbers would have shipped.
- **Check the first answer.** In the congestion-charge study, the first estimate (-4.1%) failed its placebo tests; in the A/B test, a variance-reduction step moved the estimate, which exposed a feature imbalance a standard rule of thumb had passed.
- **Ask why a result works.** The LLM search loop beat dense retrieval, but an ablation showed most of the gain came from one decision, which product categories a case involves, pointing to a design that needs one LLM call instead of sixteen.
- **Credit the stage that did the work.** Training the 3B investigation agent, SFT on checker-verified reports took it from 22/50 to 49/50; DPO added one more, which is not a measurable effect on 50 reports.
- **Evaluate the evaluator.** My own report checker was wrong in both directions (too strict, then too lenient); auditing it changed a 7B score from 1/20 to 20/20, and caught a model that wrote confident reports without reading any data.

## Tools I use

Python · SQL (DuckDB) · PyTorch · Hugging Face (Transformers, PEFT, LoRA/QLoRA, bitsandbytes) · Triton · torch.compile · vLLM · GRPO / SFT / DPO · MCP · A2A · MLflow · Ollama · LangChain / LangGraph · OpenAI API · scikit-learn · XGBoost · statsmodels (A/B testing, forecasting, causal inference) · FastAPI · Docker · Jenkins CI/CD · GitHub Actions · AWS · Kaggle / RunPod GPUs

## Contact

[LinkedIn](https://www.linkedin.com/in/divya-sharma-684344192/) · <divya24sharma07@gmail.com>
