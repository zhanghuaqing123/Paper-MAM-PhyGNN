#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List

import h5py


@dataclass(frozen=True)
class SplitEntry:
    new_group: int
    split: str
    source_group: int
    case_id: int
    power_w: float
    speed_mm_s: float
    source_file: str
    timesteps: int
    nodes: int


def _parse_group_ids(values: Iterable[int]) -> List[int]:
    return [int(v) for v in values]


def _validate_group_plan(train_groups: List[int], val_groups: List[int], test_groups: List[int]) -> List[int]:
    ordered = train_groups + val_groups + test_groups
    if not ordered:
        raise ValueError("No groups selected.")
    if len(set(ordered)) != len(ordered):
        raise ValueError(f"Duplicate source groups detected: {ordered}")
    return ordered


def _collect_available_groups(src_f: h5py.File) -> List[int]:
    groups: List[int] = []
    for key in src_f.keys():
        if key.isdigit() and isinstance(src_f[key], h5py.Group):
            groups.append(int(key))
    return sorted(groups)


def _copy_root(src_f: h5py.File, dst_f: h5py.File,
               train_groups: List[int], val_groups: List[int], test_groups: List[int]) -> None:
    if "pos" not in src_f:
        raise KeyError("Source HDF5 missing root dataset 'pos'.")
    dst_f.create_dataset("pos", data=src_f["pos"][:])
    for key, value in src_f.attrs.items():
        dst_f.attrs[key] = value
    dst_f.attrs["source_h5"] = str(src_f.filename)
    dst_f.attrs["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dst_f.attrs["num_groups"] = len(train_groups) + len(val_groups) + len(test_groups)
    dst_f.attrs["train_groups"] = ",".join(str(v) for v in train_groups)
    dst_f.attrs["val_groups"] = ",".join(str(v) for v in val_groups)
    dst_f.attrs["test_groups"] = ",".join(str(v) for v in test_groups)


def _copy_group(src_f: h5py.File, dst_f: h5py.File, new_group: int,
                source_group: int, split: str) -> SplitEntry:
    src_g = src_f[str(source_group)]
    if "T" not in src_g or "Q" not in src_g:
        raise KeyError(f"Source group {source_group} missing 'T' or 'Q'.")

    t_data = src_g["T"][:]
    q_data = src_g["Q"][:]
    dst_g = dst_f.create_group(str(new_group))
    dst_g.create_dataset("T", data=t_data)
    dst_g.create_dataset("Q", data=q_data)

    for key, value in src_g.attrs.items():
        dst_g.attrs[key] = value
    dst_g.attrs["split"] = split
    dst_g.attrs["source_group"] = int(source_group)

    return SplitEntry(
        new_group=new_group,
        split=split,
        source_group=source_group,
        case_id=int(src_g.attrs["case_id"]),
        power_w=float(src_g.attrs["power_W"]),
        speed_mm_s=float(src_g.attrs["speed_mm_s"]),
        source_file=str(src_g.attrs["source_file"]),
        timesteps=int(t_data.shape[0]),
        nodes=int(t_data.shape[1]),
    )


def _write_readme(readme_path: Path, source_h5: Path, output_h5: Path,
                  entries: List[SplitEntry], train_groups: List[int],
                  val_groups: List[int], test_groups: List[int]) -> None:
    lines = [
        "# Curated LPBF Split",
        "",
        f"- Source merged H5: `{source_h5}`",
        f"- Output curated H5: `{output_h5}`",
        f"- Generated at: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- Train source groups: `{train_groups}`",
        f"- Val source groups: `{val_groups}`",
        f"- Test source groups: `{test_groups}`",
        "",
        "## Group Mapping",
        "",
        "| new_group | split | source_group | case_id | P (W) | V (mm/s) | source_file | timesteps | nodes |",
        "|---:|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for item in entries:
        lines.append(
            f"| {item.new_group} | {item.split} | {item.source_group} | {item.case_id} | "
            f"{item.power_w:.0f} | {item.speed_mm_s:.0f} | {item.source_file} | "
            f"{item.timesteps} | {item.nodes} |"
        )
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_curated_merged(source_h5: Path | str, output_h5: Path | str, readme_path: Path | str,
                          train_groups: Iterable[int], val_groups: Iterable[int],
                          test_groups: Iterable[int], overwrite: bool = False) -> List[SplitEntry]:
    source_h5 = Path(source_h5)
    output_h5 = Path(output_h5)
    readme_path = Path(readme_path)
    train_list = _parse_group_ids(train_groups)
    val_list = _parse_group_ids(val_groups)
    test_list = _parse_group_ids(test_groups)
    selected = _validate_group_plan(train_list, val_list, test_list)

    if output_h5.exists() and not overwrite:
        raise FileExistsError(f"Output file exists: {output_h5}")
    if not source_h5.exists():
        raise FileNotFoundError(f"Source HDF5 does not exist: {source_h5}")

    output_h5.parent.mkdir(parents=True, exist_ok=True)
    readme_path.parent.mkdir(parents=True, exist_ok=True)
    entries: List[SplitEntry] = []

    with h5py.File(source_h5, "r") as src_f, h5py.File(output_h5, "w") as dst_f:
        available_groups = _collect_available_groups(src_f)
        missing = [gid for gid in selected if gid not in available_groups]
        if missing:
            raise ValueError(f"Requested source groups do not exist: {missing}; available={available_groups}")

        _copy_root(src_f, dst_f, train_list, val_list, test_list)
        layout = [("train", train_list), ("val", val_list), ("test", test_list)]
        new_group = 0
        for split, groups in layout:
            for source_group in groups:
                entries.append(_copy_group(src_f, dst_f, new_group, source_group, split))
                new_group += 1

    _write_readme(readme_path, source_h5, output_h5, entries, train_list, val_list, test_list)
    return entries


def _parse_csv_groups(text: str) -> List[int]:
    parts = [item.strip() for item in text.split(",") if item.strip()]
    return [int(item) for item in parts]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a curated LPBF merged H5 with fixed train/val/test order.")
    parser.add_argument("--source-h5", required=True, help="Path to source merged H5.")
    parser.add_argument("--output-h5", required=True, help="Path to output curated H5.")
    parser.add_argument("--readme-path", required=True, help="Path to split README.")
    parser.add_argument("--train-groups", required=True, help="Comma-separated source groups for train split.")
    parser.add_argument("--val-groups", required=True, help="Comma-separated source groups for val split.")
    parser.add_argument("--test-groups", required=True, help="Comma-separated source groups for test split.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output H5 if it already exists.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    entries = create_curated_merged(
        source_h5=args.source_h5,
        output_h5=args.output_h5,
        readme_path=args.readme_path,
        train_groups=_parse_csv_groups(args.train_groups),
        val_groups=_parse_csv_groups(args.val_groups),
        test_groups=_parse_csv_groups(args.test_groups),
        overwrite=bool(args.overwrite),
    )
    print(f"[INFO] Output H5: {args.output_h5}")
    print(f"[INFO] Output README: {args.readme_path}")
    print(f"[INFO] Split counts: train={len(_parse_csv_groups(args.train_groups))}, "
          f"val={len(_parse_csv_groups(args.val_groups))}, test={len(_parse_csv_groups(args.test_groups))}")
    print(f"[INFO] Total output groups: {len(entries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
