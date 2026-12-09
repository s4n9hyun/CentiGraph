# CentiGraph

CentiGraph (CEll-ceNTrIc GRAPH) is a self-supervised cell representation model for multiplexed spatial proteomics
(CODEX, CellDIVE, IBEX, MxIF, CyCIF, IMC, ...). It embeds every segmented cell of a tissue section into a 256-d vector
that combines the cell's marker intensities, an image embedding of the cell and its tissue context.

## Model

- **Cell graph:** spatial k-NN graph (k = 8). Each focal cell has a local view (1 hop, up to 9 cells) and a global
  view (4 hops, up to 134 cells).
- **Cell tokens:** marker means over a 199-marker vocabulary (`configs/vocab.tsv`; log1p, per-sample standardised),
  a measured/missing indicator per marker, relative position (dx, dy, |d|) and SimCLR ResNet-18 image features
  (64 px cell crop and 256 px tile, 256-d each), projected and summed to 512-d.
- **Backbone:** 8-layer graph Transformer (width 512, 8 heads) with a geometric attention bias, focal-cell readout.
- **Heads and losses:** cell head (256-d embedding, the inference output); context head with DINO self-distillation
  over 64 prototypes (teacher = EMA of the student) and a prototype-usage term; marker decoder that reconstructs 30%
  masked markers of the focal cell.

## Installation

```bash
git clone https://github.com/s4n9hyun/CentiGraph.git && cd CentiGraph
pip install -e .                       # Python >= 3.11, PyTorch 2.11, Triton 3.6 (exact versions: envs/train_requirements_lock.txt)
CENTIGRAPH_ROOT=/path/to/workdir bash envs/make_eval_env.sh    # evaluation env: scib 1.1.7 (with R kBET), scgraph-eval
```
Triton compiles the fused SimCLR augmentation kernel at run time and needs a C compiler (`CC`).

`CENTIGRAPH_ROOT` is the working folder for data and results (default: the folder above the repository):
`data/raw`, `data/seg`, `data/corpus`, `data/eval_prepared`, `results/`.

## Pretrained weights

https://huggingface.co/s4n9hyunlee/CentiGraph: `centigraph_e250.pt` (graph model), `image_encoder.pt` (SimCLR image
encoder), `config.json`, `vocab.tsv`.

```bash
hf download s4n9hyunlee/CentiGraph --local-dir weights
```

## Inference

```bash
python -m centigraph.evaluate embed DATASET_DIR out.npz --ckpt centigraph_e250.pt \
    --image_encoder image_encoder.pt --vocab configs/vocab.tsv --device cuda:0
```
`DATASET_DIR` holds one folder per field of view with `cells.npz` (label_id, xy_px, area, mean [n, C], names),
`meta.json` (image path, channel names, pixel size) and the image, plus a `cells.parquet` cell table.
`centigraph.eval_spora`, `centigraph.eval_crc` and `centigraph.eval_chl` build this format from public datasets.
The output `out.npz` holds `emb` [n, 256], `fov` and `cell`.

## Pretraining

Pretraining uses only public data, train-split tissues only: 598 samples, 204,021,172 cells.

- NIH-NIAID CellDIVE, IBEX and MxIF releases (IDR idr0158, Zenodo 5244551)
- University of Florida CODEX spleen and thymus (HuBMAP)
- 7 cohorts of the spora collection: ruf2023tumor, lin2023multiplexed, hoefflin2026spatial, hickey2023organization,
  haist2026lymph, monkman2024spatial, lin2023high

```bash
python scripts/download_raw.py                 # sources in configs/raw_files.tsv (corpus rows: configs/rows.tsv)
# spora cohorts: download from the spora release into data/raw/spora, then link the train-split tissues
python scripts/download/spora_link.py ruf2023tumor lin2023multiplexed hoefflin2026spatial hickey2023organization \
    haist2026lymph monkman2024spatial lin2023high
python scripts/segment_all.py                  # Cellpose-SAM segmentation (non-spora rows)
python scripts/spora_mask_cells.py             # spora cohorts: spora's own cell masks
bash scripts/pretrain.sh                       # corpus -> SimCLR image encoder -> features -> 250-epoch graph pretraining
```
The released model was trained for 250 epochs (311,312 steps, global batch 2,048) on 4 x H200 GPUs with DDP.

## Evaluation

The main benchmark is the spora-bench cell_probe task: the test splits of 9 cohorts (8 IMC, 1 CODEX; 182,842 evaluated
cells), none of which is in the pretraining corpus.

```bash
CKPT=centigraph_e250.pt IMAGE_ENCODER=image_encoder.pt EVAL_PYTHON=$CENTIGRAPH_ROOT/envs/eval/bin/python \
    bash scripts/evaluate_spora_bench.sh all
```

Means over the 9 cohorts (higher is better). KRONOS was extracted with spora-bench's KRONOS integration, with the cell
tile copied before background imputation.

| | CentiGraph | KRONOS |
|---|---:|---:|
| Bio conservation (ARI, NMI, cell-type ASW) | 0.459 | 0.336 |
| Batch correction (batch ASW, iLISI, kBET; batch = patient) | 0.544 | 0.527 |
| scGraph (reference: measured markers) | 0.811 | 0.798 |
| Spatial-neighbour overlap@8 | 0.094 | 0.063 |

`scripts/sb_linear_probe.py` (patient-grouped linear cell-type probe) and `scripts/sb_controls_k8.py` (training-free
neighbourhood baselines) are additional analyses on the same cells.

## Repository layout

| path | content |
|---|---|
| `src/centigraph/` | model, losses, data pipeline, training, image encoder, inference and metrics |
| `scripts/` | download, segmentation, corpus building, pretraining and evaluation scripts |
| `configs/` | pretraining sources, corpus rows and the marker vocabulary |
| `envs/` | environment lock files and the evaluation-env recipe |
| `tests/` | unit tests on synthetic data (`python -m unittest discover -s tests -t .`) |

## Acknowledgements

This work was supported by the Advanced GPU Utilization Support Program of the National IT Industry Promotion Agency
(NIPA), Korea.

## License

Apache License 2.0. The training and evaluation data keep the terms of their original releases.
