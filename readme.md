# UnifiedHMSL

Multi-task heterogeneous graph neural network for joint Ethereum Ponzi (contract accounts, CA) and phishing (externally owned accounts, EOA) detection, built on the Meta-IFD code base of Jin et al. (see Reference).

## Code version

This repository is a refactored release of the UnifiedHMSL implementation, organised to follow Chapter 3 of the thesis. The results reported in the thesis and the ICACS paper were measured with the earlier experimental version of the code; this release has not been re-run to regenerate them, so numbers obtained here may differ.

## Dependencies

`pip install -r requirements.txt` (PyTorch 1.13 with CUDA 11.6, PyTorch Geometric 2.4.0; the remaining packages are not pinned).

## Data

Place the raw HEIG files from the Meta-IFD release under `dataset/` (`dataset/Ponzi_unbalance`, `dataset/Phish_unbalance`, `dataset/node_hete_EOA.csv`). `dataset.py` builds the two heterogeneous graphs and the stratified 60/20/20 split of the labelled targets (seed 14) and caches them in `data/<task>/processed/data_split14.pt`.

| Graph | Target | Fraud | Legitimate | Train | Val | Test |
|---|---|---|---|---|---|---|
| Ponzi | CA | 191 | 1,151 | 804 | 269 | 269 |
| Phishing | EOA | 1,206 | 1,557 | 1,657 | 553 | 553 |

## Usage

1. Pre-train one ICVAE per task (3 epochs, Adam, lr 0.01, latent 50, batch 512 edges). The models are written to `pretrain_model/icvae_<task>.pkl` and reused for every run.

```bash
python icvae_pretrain.py --mode multi
```

2. Train and evaluate over 10 seeds (14, 21, 42, 77, 100, 7, 11, 33, 55, 88).

```bash
python run.py --mode multi --variant full --save_preds
python run.py --mode multi --variant full --seeds 14 21 42 --dump_gates --out_dir result/gates
```

3. Single-task counterpart (same architecture, one head):

```bash
python run.py --mode single --task Ponzi --variant full
python run.py --mode single --task Phish --variant full
```

### Training settings (defaults)

| Setting | Value |
|---|---|
| Convolution layers / hidden size | 2 / 128 |
| Neighbour sampling | 2 hops, at most 100 per relation |
| Batch size | 64 target nodes per graph |
| Optimiser | Adam, lr 0.001, weight decay 5e-4 |
| Epochs / early stopping | at most 100; stop when validation Macro-F1 has not improved for more than 20 epochs (stop epoch = best epoch + 21) |
| λ / triplet margin | 0.1 / 0.3 |
| Latent draws K | 3 |
| Dropout | 0.3, only in CPA, TCG and the MLP fusion control |

### Ablation and fusion controls (`--variant`)

| Variant | Change with respect to the full model | Trainable GNN parameters (multi-task) |
|---|---|---|
| `full` | CPA + TCG | 538,122 |
| `no_icvae` | relation views are L1-normalised copies of the raw features | 538,122 |
| `no_slog` | raw-feature path and TCG receive unscaled features | 538,122 |
| `no_triplet` | λ = 0 | 538,122 |
| `no_cpa` | h′g = hg, h′c = hc, TCG kept | 339,978 |
| `cpa_fixed_gate` | CPA gates fixed at 0.5 (no query/key projections), value projections, residuals and TCG kept | 406,026 |
| `no_tcg` | CPA kept, fixed fusion 0.5 h′g + 0.5 h′c | 536,072 |
| `mean_fusion` | no CPA/TCG, 0.5 (hg + hc) (MT-HGNN) | 337,928 |
| `concat_fusion` | no CPA/TCG, W [hg; hc] | 403,720 |
| `matched_fusion` | no CPA/TCG, MLP 256 → 260 → 128 with tanh and dropout 0.3, on [hg; hc] | 538,384 |
| `gen_only` | generative path only | 334,088 |
| `raw_only` | raw-feature path only, no views and no triplet | 201,992 |

A single-task model has one head fewer (−258 parameters). Each frozen ICVAE has 12,466 parameters. The counts include the four scalar `skip` parameters kept from Meta-IFD's convolution, which are not used in the forward pass.

## Outputs (`result/`)

* `runs_<tag>.csv`: per seed and task, confusion matrix, Precision, Recall, F1, Macro-F1, best and stop epoch, total optimisation steps and steps up to the best epoch, training time without validation, validation time, total time, test inference time with the model in memory and including loading the checkpoint from disk, peak GPU memory, parameter counts.
* `summary_<tag>.csv`: mean ± sample standard deviation over seeds, and min–max ranges of best epoch, stop epoch and total steps.
* `preds_<tag>_<task>.csv` (`--save_preds`): `seed,split,node_id,y_true,prob,y_pred` for validation and test at the selected checkpoint.
* `gates_<tag>.csv` (`--dump_gates`): CPA and TCG gate values of the labelled test targets at initialisation and at the selected checkpoint. The model is re-seeded after the initial gate pass, so the flag does not change training.
* `ckpt/` (`--save_ckpt`): selected checkpoint per seed.

## Analysis scripts (`scripts/`)

```bash
python scripts/metrics_from_cm.py result/runs_multi_full.csv
python scripts/cm_from_predictions.py result/preds_multi_full_Ponzi.csv
python scripts/welch_holm.py
python scripts/gate_stats.py result/gates/gates_multi_full.csv
python scripts/ponzi_threshold.py result/preds_multi_full_Ponzi.csv --out result/threshold_ponzi
```

## Credit

The data pipeline, ICVAE and the base graph encoder come from the Meta-IFD repository (https://github.com/GISec-Team/Meta-IFD), which does not state a license; all rights to that code remain with its authors.

## Reference

```bibtex
@article{jin2025enhancing,
  author={Jin, Chengxiang and Zhou, Jiajun and Xie, Chenxuan and Yu, Shanqing and Xuan, Qi and Yang, Xiaoniu},
  journal={IEEE Transactions on Information Forensics and Security},
  title={Enhancing Ethereum Fraud Detection via Generative and Contrastive Self-Supervision},
  volume={20},
  pages={839-853},
  year={2025},
  doi={10.1109/TIFS.2024.3521611}
}

@inproceedings{luong2026unifiedhmsl,
  author={Luong, Minh Duong and Nguyen, Binh Minh},
  title={Multi-Task Heterogeneous Graph Neural Networks for Ethereum Ponzi and Phishing Detection},
  booktitle={The 10th International Conference on Algorithms, Computing and Systems (ICACS 2026)},
  year={2026}
}
```

Thesis: Lương Minh Dương, *Mạng nơ-ron đồ thị dị thể đa nhiệm cho phát hiện lừa đảo Ponzi và phishing trên Ethereum*, Luận văn thạc sĩ, Đại học Bách khoa Hà Nội, 2026.
