# Data Layout

This repository does not track the formal LPBF HDF5 dataset in Git.

Place the curated dataset file at:

```text
data/merged_thermal_data_lpbf_formal_10tr_3val_3te_withQ.h5
```

The default training config `configs/paper_train.yaml` expects exactly this path.

Recommended source:

- dataset repo: `https://huggingface.co/datasets/zhanghuaqing/MAM-PhyGNN`
- filename: `merged_thermal_data_lpbf_formal_10tr_3val_3te_withQ.h5`
- expected SHA256: `670b591d5e4b2443ee930a8c0660a95666bde277ce1b358c29af16d16604a12f`

Example download:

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

The dataset repository also includes `split_info.md` with the split metadata used for the paper.

If you need to rebuild the curated file from raw single-case HDF5 files:

1. Use `tools/data_generation/generate_lpbf_q_and_merge.py` to generate non-zero moving heat source `Q` and merge cases.
2. Use `tools/data_generation/create_curated_lpbf_split.py` to produce the fixed train/val/test split used in the paper.

The formal split used by the paper is:

- Train source groups: `[0, 2, 3, 5, 6, 7, 8, 9, 10, 14]`
- Val source groups: `[1, 11, 13]`
- Test source groups: `[4, 12, 15]`
