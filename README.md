# Paper-MAM-PhyGNN

Minimal reproduction repository for the paper experiments built on top of the current `MAM-PhyGNN` codebase.

This repository keeps only the training, evaluation, rollout, dataset, and model code required to reproduce the thermal LPBF experiments. Research notes, archived experiments, and machine-specific runtime artifacts are intentionally excluded.

## Scope

- `train.py`: training + validation + final test
- `test.py`: lightweight numerical evaluation
- `test_and_visualize.py`: standard window evaluation and long-rollout evaluation
- `src/datasets/`: LPBF thermal dataset loading and graph construction
- `src/models/`: MAM-PhyGNN model and two ablation baselines
- `tools/data_generation/`: optional scripts for rebuilding the formal LPBF dataset with `Q`

## Tested software stack

The original experiments were run with:

- Python 3.9
- PyTorch 2.0.0
- torchvision 0.15.0
- torch-geometric 2.6.1
- accelerate 1.10.1

Other Python dependencies are listed in `requirements.txt`.

## Environment setup

Install PyTorch and PyG first using the official installation instructions that match your CUDA version.

Then install the remaining Python dependencies:

```bash
pip install -r requirements.txt
```

## Data preparation

This repository expects the curated LPBF dataset at:

```text
data/merged_thermal_data_lpbf_formal_10tr_3val_3te_withQ.h5
```

Download the file from the Hugging Face dataset repository:

- dataset repo: `https://huggingface.co/datasets/zhanghuaqing/MAM-PhyGNN`
- filename: `merged_thermal_data_lpbf_formal_10tr_3val_3te_withQ.h5`
- expected SHA256: `670b591d5e4b2443ee930a8c0660a95666bde277ce1b358c29af16d16604a12f`

One simple way is:

```bash
pip install -U huggingface_hub
python - <<'PY'
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="zhanghuaqing/MAM-PhyGNN",
    repo_type="dataset",
    filename="merged_thermal_data_lpbf_formal_10tr_3val_3te_withQ.h5",
    local_dir="data",
)
PY
```

See [data/README.md](data/README.md) for the split definition and the optional regeneration tools.

## Training

Single-process training:

```bash
python train.py --file configs/paper_train.yaml
```

Optional `accelerate` launch:

```bash
accelerate launch --config_file configs/accelerate.yaml train.py --file configs/paper_train.yaml
```

Generated artifacts:

- checkpoints: `outputs/paper_main/ckpts/`
- logs: `outputs/paper_main/logs/`
- TensorBoard runs: `outputs/paper_main/runs/`

## Standard test

```bash
python test.py --file configs/paper_train.yaml
```

## Standard window evaluation with visualization

```bash
python test_and_visualize.py \
  --config configs/paper_train.yaml \
  --checkpoint outputs/paper_main/ckpts/ckpt-paper_main-val \
  --save_format both \
  --visualize_windows 0 1 2 \
  --time_indices 0 3 6 9 \
  --output_name eval_standard
```

## Long-rollout evaluation

```bash
python test_and_visualize.py \
  --config configs/paper_train.yaml \
  --checkpoint outputs/paper_main/ckpts/ckpt-paper_main-val \
  --long_rollout \
  --rollout_steps 50 \
  --start_window 0 \
  --rollout_time_indices 9 19 29 39 49 \
  --output_name eval_long_rollout
```

## Repository notes

- The default config uses relative paths and writes all runtime artifacts under `outputs/` and `runtime_data/`.
- `data_root_dir` is set to `runtime_data`, so processed graph caches will be generated under `runtime_data/processed/`.
- The thermal dataset file itself is intentionally not tracked by Git; it is distributed through the Hugging Face dataset repo above.
- The current code keeps the original training and evaluation logic from the source repository; this repository only trims unrelated files and machine-specific paths.
