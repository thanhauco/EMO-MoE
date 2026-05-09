# EMO: Pretraining Mixture of Experts for Emergent Modularity

**Paper:** [arXiv:2605.06663](https://arxiv.org/abs/2605.06663)  
**Authors:** Ryan Wang, Akshita Bhagia, Sewon Min et al.  
**Institution:** AI2 (Allen Institute for AI)  

---

## Core Problem

Standard large language models are **monolithic** — even for narrow tasks, you must load the entire model. Mixture-of-Experts (MoE) models promise selective activation, but prior MoE approaches still break down when you restrict to a subset of experts at inference time.

## Key Contribution: Emergent Modularity

**EMO** uses **document-level expert routing** during pretraining to induce semantically cohesive expert groupings that emerge naturally from the data — no domain labels required.

### How It Works

| Aspect | Standard MoE | EMO |
|--------|-------------|-----|
| Routing granularity | Per-token | Per-document |
| Expert specialization | Arbitrary | Domain-aligned clusters |
| Subset deployment | Sharp degradation | ~1-3% drop at 25% experts |
| Modularity | Engineered | Emergent |

### Architecture

```
Input Document → Router → Select Top-K Experts → Process → Combine Outputs
                  ↓
         Document-level signal ensures tokens from
         same document share expert pool, inducing
         semantic clustering of experts
```

### Expert Routing & Specialization

The router produces a **gating distribution** over experts for each document:
- Documents from similar domains get routed to overlapping expert pools
- Over training, experts naturally specialize into domain clusters:
  - **Code experts** — handle programming, algorithms
  - **Math experts** — handle equations, proofs
  - **Science experts** — handle research, experiments
  - **Language experts** — handle writing, grammar, translation
  - **Knowledge experts** — handle facts, history, geography

### Key Results

| Configuration | Performance Retention | Active Parameters |
|---------------|----------------------|-------------------|
| 100% experts (full) | 100% (baseline) | 14B |
| 50% experts | ~99% | 7B |
| 25% experts | ~97-99% | 3.5B |
| 12.5% experts | ~95-97% | 1.75B |

- **14B total parameters**, 1B active per input
- Trained on **1T tokens**
- Expert groups are **composable** — load only the experts you need
- Individual modules can be **upgraded independently**

## Implications

1. **Memory-efficient deployment** — load only relevant experts for your domain
2. **Composability** — mix and match expert modules for different applications
3. **Incremental updates** — retrain/fine-tune specific expert clusters without touching others
4. **Interpretability** — expert routing patterns reveal what the model "thinks" about input domains

---

## Demo Application

The `emo/` directory contains a full-stack interactive demo that lets you:

- **Visualize** expert routing — see which experts activate for different input domains
- **Explore** expert specialization — domain clusters that emerge from training
- **Benchmark** subset deployment — measure performance at 100%/50%/25%/12.5% expert retention
- **Compare** document-level vs token-level routing
- **Compose** custom expert mixtures and test their performance

```bash
cd emo
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:8005
```
