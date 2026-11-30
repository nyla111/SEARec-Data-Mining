# SEARec: Semantic-Enhanced Aligned Generative Recommendation

SEARec is a generative sequential recommender. It represents each item as a short sequence of discrete codes learned by an RQ-VAE tokenizer, and a T5-style encoder-decoder generates the code sequence of the next item a user will interact with. We train the tokenizer and recommender together with cyclic co-training, two alignment objectives, and an optional item-feature adapter. On three sparse Amazon datasets, SEARec improves Recall@10 over SASRec, GRU4Rec, and BPR-MF by a factor of 2.5–4×.

This repository contains the code, data analysis, baselines, and results of our final project for COMP4040 *Data Mining and Big Data Analytics* (VinUniversity, Spring 2026).

**Data analysis notebook:** [notebooks/SEARec_Data_Analysis.ipynb](notebooks/SEARec_Data_Analysis.ipynb)

---

## Method

Generative recommenders treat next-item prediction as sequence generation: each item receives an identifier made of a few discrete tokens, and the model decodes the identifier of the next item token by token. The recommender can only be as good as the code space it generates in, so SEARec focuses on keeping the tokenizer and the recommender aligned throughout training.

| Component | What it does |
|---|---|
| Cyclic co-training | Alternates updates between the tokenizer and the recommender so that each adapts to the other. |
| Symmetric KL alignment | Aligns the code distributions of the encoded user sequence and the target item. |
| Decoder-level contrastive loss | Aligns decoder representations with target-item representations. |
| Feature adapter (optional) | An MLP that injects 256-d item features into the encoder. |

"Semantic" in SEARec refers to structure in the learned code space. The 256-d item features are SASRec collaborative embeddings, not text embeddings.

The encoder-decoder and RQ-VAE backbone is adapted from ETEGRec (Liu et al., SIGIR 2025); see [Acknowledgements](#acknowledgements).

## Data analysis

We use three Amazon Reviews 2023 categories, 5-core filtered with leave-one-out splits:

| Dataset | Users | Items | Interactions | Density | Avg. seq. length | Item-popularity Gini |
|---|---:|---:|---:|---:|---:|---:|
| Video Games | 94,762 | 25,612 | 801,484 | 0.168% | 7.68 | 0.692 |
| Musical Instruments | 57,439 | 24,587 | 506,513 | 0.178% | 7.40 | 0.620 |
| Industrial & Scientific | 50,985 | 25,848 | 409,535 | 0.124% | 6.31 | 0.587 |

All three datasets are extremely sparse, user histories are short, and interactions concentrate on a small fraction of popular items. These properties limit what ID-based sequential models can learn from each user. They motivate representing items through shared discrete codes, so that rare items borrow signal from similar ones. The [notebook](notebooks/SEARec_Data_Analysis.ipynb) quantifies each property and links it to a modelling choice.

<p align="center">
  <img src="notebooks/exports/SEARec_Data_Analysis_exports/images/fig5_lorenz_curve.png" width="48%" alt="Lorenz curve of item popularity">
  <img src="notebooks/exports/SEARec_Data_Analysis_exports/images/fig3_seq_length_dist.png" width="48%" alt="Sequence length distribution">
</p>

## Results

All metrics use full-catalog ranking on the test split: the target is ranked against every item (about 25K per dataset), which gives much lower absolute values than sampled evaluation.

**Recall@10 / NDCG@10**

| Method | Video Games | Musical Instruments | Industrial & Scientific |
|---|---|---|---|
| BPR-MF | – | – | 0.0130 / 0.0064 |
| GRU4Rec | 0.0212 / 0.0100 | 0.0236 / 0.0118 | 0.0133 / 0.0069 |
| SASRec | 0.0222 / 0.0110 | 0.0241 / 0.0118 | 0.0136 / 0.0072 |
| **SEARec** | **0.0908 / 0.0479** | **0.0603 / 0.0322** | **0.0419 / 0.0219** |

BPR-MF is the mean over 3 seeds ([outputs/bprmf_scientific_suite.md](outputs/bprmf_scientific_suite.md)).

Training logs for the SEARec runs and ablations are in [outputs/training_logs/](outputs/training_logs/).

**Further findings**

- **Fine-tuning matters.** End-to-end fine-tuning after pre-training improves Industrial & Scientific by +29% Recall@10 and +33% NDCG@10.
- **Healthy code space.** All three RQ-VAE codebook levels remain fully used after training (256/256 codes, no dead codes). See [docs/codebook_analysis.md](docs/codebook_analysis.md) and the figures in [outputs/figures/](outputs/figures).
- **Ablation is inconclusive at short budgets.** On Industrial & Scientific with a reduced, single-seed schedule, removing any single component changes Recall@10 by at most 0.001:

| Variant | R@10 | N@10 |
|---|---:|---:|
| Full SEARec | 0.0399 | 0.0210 |
| w/o KL alignment | 0.0399 | 0.0209 |
| w/o decoder contrastive loss | 0.0398 | 0.0208 |
| w/o both alignment losses | 0.0402 | 0.0210 |
| w/o feature adapter | 0.0408 | 0.0213 |

These differences are within single-seed variance, so we do not attribute gains to individual components. A full-schedule, multi-seed ablation is future work.

## Repository structure

```text
.
├── main.py, model.py, trainer.py, data.py,     # SEARec model and training
│   layers.py, vq.py, utils.py, metrics.py
├── config/                     # per-dataset training configs
├── RQVAE/                      # RQ-VAE tokenizer pre-training
├── run.sh, run_game.sh         # training entry points
├── baselines/
│   ├── sequential/             # SASRec and GRU4Rec
│   └── bprmf/                  # BPR-MF
├── notebooks/
│   ├── SEARec_Data_Analysis.ipynb
│   └── exports/                # rendered figures and PDF/Rmd exports
├── scripts/                    # analysis, ablation, and result-parsing utilities
├── outputs/                    # result tables, ablation CSV, codebook statistics and figures
└── docs/                       # codebook analysis, dataset provenance
```

## Getting started

### Requirements

```bash
pip install torch numpy accelerate faiss-cpu tqdm scikit-learn transformers pyyaml
```

We used `torch 2.4` with CUDA 12.1. Use `faiss-gpu` if available.

### Data and checkpoints

Large files are not tracked in Git.

- **Preprocessed datasets and SASRec item embeddings:** available from the [ETEGRec data release](https://drive.google.com/drive/folders/1KiPpB7uq7eFc4qB74cFOxhtY3H8nWgAI). Place them under `dataset/`:

  ```text
  dataset/scientific/scientific.{train,valid,test}.jsonl
  dataset/scientific/scientific_emb_256.npy
  dataset/scientific/256-512-256-128.rqvae.pth   # pre-trained RQ-VAE (from the release, or ours below)
  ```

  The other datasets use the same layout (`game`, `instrument`).

- **Our trained checkpoints** (SEARec per dataset, RQ-VAE tokenizer, ablation variants): [huggingface.co/nyla111/searec](https://huggingface.co/nyla111/searec)

### Training

```bash
bash run.sh               # Industrial & Scientific
bash run_game.sh          # Video Games
bash run_instrument.sh    # Musical Instruments
```

To pre-train the RQ-VAE tokenizer:

```bash
cd RQVAE && bash run_pretrain.sh
```

### Ablations and analysis

```bash
bash scripts/run_ablation_scientific.sh                 # component ablation (runs sequentially)
python scripts/parse_training_results.py                # collect metrics from logs/
python scripts/analyze_codebook_utilization.py --config ./config/scientific.yaml --tag before
python scripts/plot_codebook_utilization.py
```

### Baselines

See [baselines/sequential/README.md](baselines/sequential/README.md) for SASRec and GRU4Rec, and [baselines/bprmf/README.md](baselines/bprmf/README.md) for BPR-MF.

## Team

| Member | Contributions |
|---|---|
| Nguyen Tran Nhat Minh | Model implementation, full-schedule experiments, ablations, codebook analysis |
| Trinh To Thao Nhi | Data analysis notebook, SASRec/GRU4Rec baselines, report writing and figures, project coordination |
| Nguyen Hoang Nam | Report drafting, repository organization |

## Acknowledgements

The encoder-decoder and RQ-VAE backbone (`main.py`, `model.py`, `trainer.py`, `data.py`, `layers.py`, `vq.py`, `utils.py`, `metrics.py`, `RQVAE/`) is adapted from the official ETEGRec implementation by Enze Liu et al. ([BishopLiu/ETEGRec](https://github.com/BishopLiu/ETEGRec), mirrored at [RUCAIBox/ETEGRec](https://github.com/RUCAIBox/ETEGRec)). That repository does not specify a license, so those files remain the work of their original authors.

> Enze Liu, Bowen Zheng, Cheng Ling, Lantao Hu, Han Li, and Wayne Xin Zhao. *Generative Recommender with End-to-End Learnable Item Tokenization.* SIGIR 2025. [doi:10.1145/3726302.3729989](https://doi.org/10.1145/3726302.3729989)

The preprocessed datasets and SASRec item embeddings come from the ETEGRec data release, derived from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/).

## License

Our own code, analysis, and documentation are released under the [MIT License](LICENSE). Files adapted from ETEGRec are excluded (see above), and `baselines/bprmf/` keeps its original MIT license.
