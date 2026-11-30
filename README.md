# SEARec: Semantic-Enhanced Aligned Generative Recommendation

SEARec is a generative sequential recommender built on [ETEGRec](https://doi.org/10.1145/3726302.3729989) (Liu et al., SIGIR 2025). Items are represented as short sequences of discrete codes learned by an RQ-VAE tokenizer, and a T5-style encoder-decoder generates the code sequence of the next item a user will interact with. SEARec extends the ETEGRec training recipe with cyclic co-training of the tokenizer and recommender, two additional alignment objectives, and an optional item-feature adapter.

This repository contains the code, data analysis, baselines, and report for the final project of COMP4040 *Data Mining and Big Data Analytics* (VinUniversity, Spring 2026).

**Report:** [docs/searec_report.pdf](docs/searec_report.pdf) &nbsp;·&nbsp; **Data analysis:** [notebooks/SEARec_Data_Analysis.ipynb](notebooks/SEARec_Data_Analysis.ipynb)

---

## Overview

Generative recommenders turn next-item prediction into sequence generation: each item is given an identifier made of a few discrete tokens, and the model decodes the identifier of the next item token by token. The quality of these identifiers is central, because the recommender can only be as good as the code space it generates in.

ETEGRec trains the item tokenizer and the recommender jointly rather than freezing the tokenizer after pre-training. SEARec keeps this backbone and adds:

| Component | Purpose |
|---|---|
| Cyclic co-training | Alternates updates between the tokenizer and the recommender so that each adapts to the other. |
| Symmetric KL alignment | Aligns the code distributions of the encoded user sequence and the target item. |
| Decoder-level contrastive loss | Aligns decoder representations with target-item representations. |
| Feature adapter (optional) | An MLP that injects 256-d item features into the encoder. |

"Semantic" in SEARec refers to structure in the learned code space. The 256-d item features are SASRec collaborative embeddings from the ETEGRec data release, not text embeddings.

<p align="center"><img src="asset/model.png" width="85%" alt="ETEGRec backbone architecture"></p>
<p align="center"><em>The ETEGRec dual encoder-decoder backbone that SEARec builds on (figure from Liu et al., 2025).</em></p>

## Data

Three Amazon Reviews 2023 categories, 5-core filtered with leave-one-out splits, as preprocessed by the ETEGRec authors:

| Dataset | Users | Items | Interactions | Density | Avg. seq. length | Item-popularity Gini |
|---|---:|---:|---:|---:|---:|---:|
| Video Games | 94,762 | 25,612 | 801,484 | 0.168% | 7.68 | 0.692 |
| Musical Instruments | 57,439 | 24,587 | 506,513 | 0.178% | 7.40 | 0.620 |
| Industrial & Scientific | 50,985 | 25,848 | 409,535 | 0.124% | 6.31 | 0.587 |

All three datasets are extremely sparse, sequences are short, and interactions concentrate on a small fraction of popular items. The [data analysis notebook](notebooks/SEARec_Data_Analysis.ipynb) quantifies these properties and explains why they make the task hard for both ID-based and generative recommenders. Rendered figures are in [notebooks/exports/](notebooks/exports/SEARec_Data_Analysis_exports/images).

## Results

All metrics use full-catalog ranking on the test split (the target is ranked against every item, roughly 25K per dataset), so absolute values are much lower than those from sampled evaluation.

**SEARec vs. ETEGRec**

| Dataset | SEARec R@10 | SEARec N@10 | ETEGRec R@10 † | ETEGRec N@10 † |
|---|---:|---:|---:|---:|
| Video Games | 0.0908 | 0.0479 | 0.0947 | 0.0507 |
| Musical Instruments | 0.0603 | 0.0322 | 0.0624 | 0.0331 |
| Industrial & Scientific | 0.0419 | 0.0219 | 0.0455 | 0.0241 |

† Values reported in the ETEGRec paper. SEARec is within 3–8% of these values; we did not reproduce ETEGRec under our own compute budget.

**Baselines (Recall@10 / NDCG@10)**

| Method | Video Games | Musical Instruments | Industrial & Scientific |
|---|---|---|---|
| BPR-MF | – | – | 0.0130 / 0.0064 |
| GRU4Rec | 0.0212 / 0.0100 | 0.0236 / 0.0118 | 0.0133 / 0.0069 |
| SASRec | 0.0222 / 0.0110 | 0.0241 / 0.0118 | 0.0136 / 0.0072 |
| **SEARec** | **0.0908 / 0.0479** | **0.0603 / 0.0322** | **0.0419 / 0.0219** |

BPR-MF is the mean of 3 seeds ([outputs/bprmf_scientific_suite.md](outputs/bprmf_scientific_suite.md)).

**Ablation (Industrial & Scientific, reduced training schedule, single seed)**

| Variant | R@10 | N@10 |
|---|---:|---:|
| Full SEARec | 0.0399 | 0.0210 |
| w/o KL alignment | 0.0399 | 0.0209 |
| w/o decoder contrastive loss | 0.0398 | 0.0208 |
| w/o both alignment losses | 0.0402 | 0.0210 |
| w/o feature adapter | 0.0408 | 0.0213 |

The differences are within single-seed variance at this budget, so the ablation does not isolate the effect of any single component. A full-schedule, multi-seed study is left for future work. Other findings:

- Fine-tuning after pre-training improves Scientific by +29% R@10 and +33% N@10.
- All three RQ-VAE codebook levels stay fully used after training (256/256 codes, no dead codes). See [docs/codebook_analysis.md](docs/codebook_analysis.md).

## Repository structure

```text
.
├── main.py, model.py, trainer.py, data.py,     # SEARec model and training (ETEGRec backbone + extensions)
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
└── docs/                       # report, codebook analysis, dataset provenance
```

## Getting started

### Requirements

```bash
pip install torch numpy accelerate faiss-cpu tqdm scikit-learn transformers pyyaml
```

We used `torch 2.4` with CUDA 12.1. Use `faiss-gpu` if available.

### Data and checkpoints

Large files are not tracked in Git.

- **Preprocessed datasets, SASRec embeddings, and pre-trained RQ-VAE weights:** download them from the [ETEGRec data release](https://drive.google.com/drive/folders/1KiPpB7uq7eFc4qB74cFOxhtY3H8nWgAI) and place them under `dataset/`:

  ```text
  dataset/scientific/scientific.{train,valid,test}.jsonl
  dataset/scientific/scientific_emb_256.npy
  dataset/scientific/256-512-256-128.rqvae.pth
  ```

  The other datasets use the same layout (`game`, `instrument`).

- **Trained SEARec checkpoints:** [huggingface.co/nyla111/searec](https://huggingface.co/nyla111/searec)

### Training

```bash
bash run.sh          # Industrial & Scientific
bash run_game.sh     # Video Games
```

To pre-train the RQ-VAE tokenizer from scratch:

```bash
cd RQVAE && bash run_pretrain.sh
```

The repository ships configs for `scientific` and `game`. The config for `instrument` is not included yet.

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

## Acknowledgements and license

The SEARec backbone (`main.py`, `model.py`, `trainer.py`, `data.py`, `layers.py`, `vq.py`, `utils.py`, `metrics.py`, `RQVAE/`) is adapted from [RUCAIBox/ETEGRec](https://github.com/RUCAIBox/ETEGRec), which does not specify a license; those files remain the work of their original authors. The datasets and pre-trained embeddings come from the ETEGRec data release, derived from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). `baselines/bprmf/` retains its original MIT license.

All other code, analysis, and documentation in this repository were written by the project team and are released under the [MIT License](LICENSE).

## Citation

If you use this code, please cite the ETEGRec paper:

```bibtex
@inproceedings{liu2025etegrec,
  title     = {Generative Recommender with End-to-End Learnable Item Tokenization},
  author    = {Liu, Enze and Zheng, Bowen and Ling, Cheng and Hu, Lantao and Li, Han and Zhao, Wayne Xin},
  booktitle = {Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year      = {2025},
  doi       = {10.1145/3726302.3729989}
}
```
