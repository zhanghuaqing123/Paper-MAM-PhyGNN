# Data Generation Tools

本目录收口当前仍有保留价值的数据集生成脚本。

## 当前脚本

- `generate_lpbf_q_and_merge.py`
  - 功能：从 LPBF 单 case HDF5 和 `prepin` 参数生成非零移动高斯热源 `Q`，并合并为多 group merged H5。
- `create_curated_lpbf_split.py`
  - 功能：从 merged H5 中按固定 `train/val/test` group 选择与顺序，生成正式训练使用的 curated H5 和 split README。

## 当前推荐链路

1. 运行 `generate_lpbf_q_and_merge.py`，得到带 `Q` 的 merged H5。
2. 运行 `create_curated_lpbf_split.py`，得到正式训练/验证/测试划分。

## 相关说明

- 当前 formal 数据集说明见：
  - `formal_data/README_lpbf_formal_10tr_3val_3te_withQ.md`
- 旧数据生成配置与历史说明已归档到：
  - `_archive_legacy/round4/configs/data_generation/`
