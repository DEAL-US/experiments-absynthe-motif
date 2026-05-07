# GraphML GNN — Training and Explainability

Train a GNN for node classification on the GraphML graphs under `datasets/`,
then run four PyTorch Geometric explainers (GNNExplainer, PGExplainer,
GraphMaskExplainer, Captum IntegratedGradients) and measure how often the
top-K most important nodes/edges match the perturbations recorded in each
dataset's `metadata.json`.

The experiments use the Absynthe-Motif dataset, available at
https://doi.org/10.5281/zenodo.20073399.

Preprocessing details:

- The target class is the node attribute `label` from each GraphML file.
- The single input feature is the constant scalar `1.0` per node.
- The model must rely on graph structure rather than node attributes.

## Repository layout

```
gnn_explainers/                 main package
├── data.py                     GraphML parsing + GraphSample (edge_index, edge_weight)
├── model.py                    NodeGCN, ResidualNodeGCN (PyG GCNConv based)
├── training.py                 training loop, evaluation, MLflow integration, sweep
├── utils.py                    set_seed, normalize_path
└── explainability/
    ├── common.py               ranking metrics, top-K helpers
    ├── loader.py               load_artifact, graphml_to_sample, perturbation walking
    ├── viz.py                  visualization helpers used by all evaluators
    └── evaluators/
        ├── captum.py           Captum IG: nodes only
        ├── gnnexplainer.py     GNNExplainer: nodes + edges
        ├── graphmask.py        GraphMaskExplainer: nodes + edges
        └── pgexplainer.py      PGExplainer: edges only

scripts/                        CLI entry points (run from repo root)
├── train.py                    single training run or MLflow sweep
├── batch_train.py              one model per hardcoded dataset combination
├── evaluate.py                 orchestrator: runs the 4 evaluators + aggregates CSVs
├── explain_demo.py             visual demo for a single graph + target node
└── extract_results.py          pretty-print results/summary.csv
```

`artifacts/`, `datasets/`, `explanations/`, `results/`, `mlruns/` are runtime
outputs; they are not tracked in git.

## Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train

Single run with the default residual GCN:

```powershell
.\.venv\Scripts\python.exe .\scripts\train.py
```

What the script does:

- Loads every `*.graphml` from each subfolder of `datasets/` (e.g.
  `datasets/house/originals`, `datasets/cycle_5/remove_nodes`).
- Splits by graph into train / validation / test.
- Trains a GCN-based model (PyG `GCNConv` under the hood, with the adjacency
  normalization baked into `edge_weight`).
- Uses CUDA automatically when available; override with `--device cpu` or
  force CUDA with `--device cuda`.
- Reports `accuracy`, `macro_f1` and `macro_auroc`.
- Saves the trained model to `artifacts/<dataset>_<model>.pt`.
- Saves a metrics summary to `artifacts/<dataset>_<model>_summary.json`.

Available architectures:

- `gcn`: plain stacked GCN.
- `residual_gcn`: deeper variant with residual blocks and LayerNorm
  (default; needs `--num-layers >= 4`).

To track in MLflow:

```powershell
.\.venv\Scripts\python.exe .\scripts\train.py --use-mlflow
```

By default MLflow uses `sqlite:///mlflow.db` as a local backend. To send runs
to a remote server, set `MLFLOW_TRACKING_URI` or pass it on the CLI with
`--mlflow-tracking-uri`.

Common options:

```powershell
.\.venv\Scripts\python.exe .\scripts\train.py --epochs 400 --hidden-dim 64 --seed 7
.\.venv\Scripts\python.exe .\scripts\train.py --optimizer adamw
.\.venv\Scripts\python.exe .\scripts\train.py --model residual_gcn --num-layers 6 --hidden-dim 64
```

The last command saves the model as `artifacts/datasets_residual_gcn.pt`.

## Hyperparameter sweep with MLflow

```powershell
.\.venv\Scripts\python.exe .\scripts\train.py --mode sweep --epochs 200 --patience 80 --sweep-hidden-dims 32 64 --sweep-dropouts 0.2 0.4 --sweep-lrs 0.01 0.001 --sweep-seeds 42 7
```

To compare architectures inside the sweep:

```powershell
.\.venv\Scripts\python.exe .\scripts\train.py --mode sweep --sweep-models gcn residual_gcn --sweep-num-layers 4 6
```

The sweep:

- Creates a parent run in MLflow.
- Logs one nested run per hyperparameter combination.
- Logs per-epoch train/val metrics.
- Logs final validation/test metrics.
- Saves aggregated results to `artifacts/sweeps/<run_id>/`.

You can override the experiment name or tracking URI:

```powershell
.\.venv\Scripts\python.exe .\scripts\train.py --mode sweep --mlflow-experiment house-gnn
.\.venv\Scripts\python.exe .\scripts\train.py --mode sweep --mlflow-tracking-uri sqlite:///mlflow.db
.\.venv\Scripts\python.exe .\scripts\train.py --mode sweep --mlflow-tracking-uri http://your-mlflow-server:5000
```

The resolution order for the tracking URI is:

- `--mlflow-tracking-uri`
- environment variable `MLFLOW_TRACKING_URI`
- local fallback `sqlite:///mlflow.db`

And for the experiment name:

- `--mlflow-experiment`
- environment variable `MLFLOW_EXPERIMENT_NAME`
- fallback `graphml-gnn`

## Batch training across datasets

`scripts/batch_train.py` trains one model per hardcoded dataset combination
and writes a combined `results/summary.csv`:

```powershell
.\.venv\Scripts\python.exe .\scripts\batch_train.py
```

Edit the `RUNS` list at the top of the file to change which combinations get
trained.

## View results

If you tracked runs in MLflow you can launch the local UI against the same
backend used during training:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000`.

The project also writes plain-text summaries:

- single training run: `artifacts/<dataset>_<model>_summary.json`
- sweep: `artifacts/sweeps/<run_id>/sweep_results.{csv,json}`
- sweep: `artifacts/sweeps/<run_id>/best_result.json`
- batch training: `results/summary.csv` (use `scripts/extract_results.py`
  to pretty-print).

## Evaluate explainers (`scripts/evaluate.py`)

`scripts/evaluate.py` runs the four explainer evaluators and consolidates
their results into CSVs:

- `gnn_explainers.explainability.evaluators.captum` (Captum IG, nodes only)
- `gnn_explainers.explainability.evaluators.gnnexplainer` (GNNExplainer, nodes + edges)
- `gnn_explainers.explainability.evaluators.graphmask` (GraphMaskExplainer, nodes + edges)
- `gnn_explainers.explainability.evaluators.pgexplainer` (PGExplainer, edges only)

Each evaluator walks the perturbations in the dataset's `metadata.json`,
runs the explainer on the *original* graph (predicting a node whose class
changes after the perturbation) and checks whether the top-K most important
nodes/edges from the explainer overlap with the elements that the
perturbation removed. The default top-K is `5`; you can choose another fixed
K with `--top-k`. Each evaluator writes its own `summary.json`; the
orchestrator combines them. The saved explainability metrics are limited to
Hit@K and hit-rate summaries. Self-loops introduced by the adjacency
normalization are ignored on edge masks.

### Basic usage

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --n-perturbations 5
```

This produces:

- `explanations/eval_all/results_explainers.csv` — one row per explainer
  with `hit_rate_nodes`, `hit_rate_edges`, `n_perturbations`, `n_eligible`,
  `node_hit_at_k`, `edge_hit_at_k`, `node_matches`, `edge_matches`, `seed`,
  and `motif`.
- `explanations/eval_all/results_explainers_detail.csv` — one row per
  `(explainer, perturbation)` with `target_node`, `removed_nodes`,
  `removed_edges`, top-K nodes/edges, `prediction_matches_label_before`,
  `has_node_match` / `has_edge_match`.
- One subdirectory per explainer (`captum_eval/`, `gnnexplainer_eval/`,
  `graphmask_eval/`, `pgexplainer_eval/`) with its `summary.json` and the
  per-perturbation PNGs.

### Arguments

Common arguments forwarded to all four sub-evaluators:

| arg | default |
|---|---|
| `--dataset-dir` | `datasets/house_cycle5_star5` |
| `--artifact` | `results/multimotif_house_cycle5_star5/datasets_residual_gcn.pt` |
| `--n-perturbations` | `5` |
| `--top-k` | `5` |
| `--top-k-ratio` | unset; use only to evaluate by percentage instead of fixed K |
| `--top-k-edges-ratio` | same as `--top-k-ratio` |
| `--seed` | `42` |
| `--device` | `auto` (CUDA when available, otherwise CPU) |
| `--motif` | `None` (no filter) |
| `--require-correct-prediction` | off |

Orchestrator-only arguments:

| arg | description |
|---|---|
| `--output-dir` | root for CSVs and per-explainer subdirs (default `explanations/eval_all`) |
| `--explainers` | subset to run: `captum_ig`, `gnnexplainer`, `graphmask`, `pgexplainer` |
| `--skip-run` | skip running the evaluators and only re-aggregate existing `summary.json` files |

Per-explainer arguments (`--gnn-epochs`, `--pg-lr`, `--gm-num-layers`,
`--top-k-edges`, `--perturbation-types`, ...) keep the defaults of each
sub-evaluator. To override them, run the evaluator directly:

```powershell
.\.venv\Scripts\python.exe -m gnn_explainers.explainability.evaluators.gnnexplainer --artifact ... --gnn-epochs 500
```

### Examples

Quick smoke test (1 perturbation per explainer):

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --n-perturbations 1
```

Use a fixed K:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --top-k 5
```

Different ratios for nodes and edges:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --top-k-ratio 0.5 --top-k-edges-ratio 0.25
```

Filter by motif and run only two explainers:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --motif house --explainers gnnexplainer pgexplainer
```

Re-aggregate CSVs without re-running the evaluators:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --skip-run
```

Strict evaluation using only targets the model classifies as `label_before`
on the original graph:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --require-correct-prediction
```

### Notes

- Each evaluator runs as an isolated subprocess. If one fails, the
  orchestrator prints a warning and continues; the final CSVs only contain
  the evaluators that finished OK.
- Captum IG produces no edge masks, so its `hit_rate_edges` /
  `has_edge_match` columns are blank. PGExplainer produces no node masks,
  so its `hit_rate_nodes` / `has_node_match` columns are blank.
- By default every label-changing target from `metadata.json` is
  evaluable. The column `prediction_matches_label_before` separates cases
  where the model already classifies the target as the pre-perturbation
  label. Use `--require-correct-prediction` to filter these from the run.

## Visual explainability demo

`scripts/explain_demo.py` runs one or more explainers on a single test
graph and target node, saving a side-by-side PNG (node importance vs.
edge importance) per explainer.

```powershell
.\.venv\Scripts\python.exe .\scripts\explain_demo.py --artifact .\results\multimotif_house_cycle5_star5\datasets_residual_gcn.pt --graph-index 3 --target-node 5
```

Runs all four explainers by default; restrict with
`--explainers gnnexplainer captum`.
