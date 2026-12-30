# Hi, I'm Divya Sharma

**Data Scientist | LLMs & Generative AI | RAG & Agentic Systems**

~3 years building LLM agents, enterprise RAG and ML models in industry · M.Tech, IIT Mandi (Machine Learning).
Recent work: LLM post-training (SFT, DPO) with code-verified rewards, LLM-driven retrieval, a custom Triton kernel, fine-tuning (LoRA/QLoRA), and evaluation with paired significance tests, all measured on real GPUs.

**How I work:** every project here has a results table from a real run, the hardware it ran on, a failure analysis, and tests in CI. No number is estimated where it could be measured.

## Featured projects

### Applied AI: agents, retrieval, evaluation

| Project | What it shows | Key results (measured) |
| --- | --- | --- |
| [support-agent-lab](https://github.com/iamdivyasharma/support-agent-lab) | Retrieval for a banking support agent on τ³-bench (698 policy documents, 97 cases): five retrievers scored on the benchmark's own document labels, then an LLM-driven search loop, an ablation of where its gain comes from, and a capacity and cost design | Dense retrieval 2.3× BM25 recall; hybrid, reranking and query rewriting all hurt · **LLM search loop + dense backfill: recall 0.56 → 0.66 (+0.10, 95% CI +0.07 to +0.13)** · ablation: the LLM's choice of product categories carries ~85% of the gain |
| [crypto-aml-agent](https://github.com/iamdivyasharma/crypto-aml-agent) | Illicit Bitcoin transaction detection (XGBoost vs a graph neural network, temporal split, SHAP reason codes, drift diagnosis), plus an LLM investigation agent whose every claim is checked by code, trained with that checker as the reward | Illicit F1 0.79 · 94% precision at a 5% review budget · **SFT + DPO: Qwen2.5-3B passes 22/50 → 50/50 held-out reports** (McNemar p < 0.0001), matching the 7B teacher at 1.4× its speed |
| [experimentation-lab](https://github.com/iamdivyasharma/experimentation-lab) | Decision science on real public data: A/B test readout and uplift targeting (Criteo, 14M users), 7-day demand forecasting with an honest backtest, and a causal study of the 2025 Manhattan congestion charge (NYC taxi trips), all in SQL (DuckDB) + Python, plus a casebook of analytical mistakes | Visits +27% (CI +26% to +28%) · top 30% by uplift = 81% of incremental visits · forecast MAPE 6.8%, 26% better than naive · congestion charge: plain DiD failed its placebos; corrected design finds no clear effect (-1.8%, CI -3.7% to +0.2%) |

### LLM training and efficiency

| Project | What it shows | Key results (measured) |
| --- | --- | --- |
| [llm-lifecycle-lab](https://github.com/iamdivyasharma/llm-lifecycle-lab) | The LLM lifecycle from raw data: curation and decontamination, a BPE tokenizer, a GPT trained from scratch with a scaling study, and a fused RMSNorm kernel in Triton. Next: post-training (SFT, DPO, reward model, GRPO), multi-GPU training and TensorRT-LLM serving on financial-report reasoning | **Triton RMSNorm (T4): 9.4× faster than PyTorch eager, 1.14× faster than torch.compile, on par with Liger-Kernel**, 67–76% of peak memory bandwidth · +12.8% training throughput in the GPT |
| [intent-qlora](https://github.com/iamdivyasharma/intent-qlora) | LoRA vs QLoRA vs prompting vs a classical baseline on 77 banking-support intents (Banking77), on a single Kaggle T4 | LoRA Qwen2.5-1.5B **92.6%** vs TF-IDF 91.3% · 0.5B reaches 92.0% at **2.4× lower latency** · with 10 examples per intent: 80.9% vs 74.5% |
| [llm-sizing](https://github.com/iamdivyasharma/llm-sizing) | Calculator for GPU memory, training time and serving limits (weights, KV cache, activations, LoRA/QLoRA, quantization), tested against my own runs | Predicts **90–94%** of measured peak memory in 4 runs · shows when QLoRA actually saves memory (7B: 11.6 vs 19.0 GB) |

## What the measurements taught me

- **Right-size the model to the task.** For the investigation agent, 7B was the floor: 3B was 3.5× faster but failed 85% of reports; a 12B model gave no quality gain on a 6 GB GPU and ran about 9× slower.
- **QLoRA is not automatically cheaper.** At 1.5B parameters, 16-bit LoRA used *less* memory than QLoRA (12.1 vs 13.7 GB) because activations, not weights, dominate; the 4-bit saving only wins from about 7B up.
- **Check the first answer.** In the congestion-charge study, the first estimate (-4.1%) failed its placebo tests; in the A/B test, a variance-reduction step moved the estimate, which exposed a feature imbalance a standard rule of thumb had passed.
- **Ask why a result works.** The LLM search loop beat dense retrieval, but an ablation showed most of the gain came from one decision, which product categories a case involves, pointing to a design that needs one LLM call instead of sixteen.
- **Credit the stage that did the work.** Training the 3B investigation agent, SFT on checker-verified reports took it from 22/50 to 49/50; DPO added one more, which is not a measurable effect on 50 reports.
- **Evaluate the evaluator.** My own report checker was wrong in both directions (too strict, then too lenient); auditing it changed a 7B score from 1/20 to 20/20, and caught a model that wrote confident reports without reading any data.

## Tools I use

Python · SQL (DuckDB) · PyTorch · Hugging Face (Transformers, PEFT, LoRA/QLoRA, bitsandbytes) · Triton · torch.compile · vLLM · MLflow · Ollama · LangChain / LangGraph · OpenAI API · scikit-learn · XGBoost · statsmodels (A/B testing, forecasting, causal inference) · FastAPI · Docker · Jenkins CI/CD · GitHub Actions · AWS · Kaggle / RunPod GPUs

## Contact

[LinkedIn](https://www.linkedin.com/in/divya-sharma-684344192/) · <divya24sharma07@gmail.com>
