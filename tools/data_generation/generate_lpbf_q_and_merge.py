#!/usr/bin/env python3
"""
Generate non-zero moving Gaussian heat source Q for LPBF sampled HDF5 files
and merge multiple single-case files into one multi-group HDF5 file.

Design choices:
- Heat source model: 2D moving Gaussian surface flux converted to volumetric
  source by dividing an effective depth.
- Laser power/speed: parsed from filename (e.g. 300w_900mm).
- Other laser settings: parsed from a FLOW-3D prepin file.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


FILENAME_PATTERN = re.compile(
    r"^case(?P<case_id>\d+?)_(?P<power_w>\d+)w_(?P<speed_mm_s>\d+)mm",
    re.IGNORECASE,
)


@dataclass
class CaseMeta:
    path: Path
    case_id: int
    power_w: float
    speed_mm_s: float
    speed_m_s: float


@dataclass
class PrepinMeta:
    beam_radius_m: float
    beam_depth_m: float
    x0_m: float
    y0_m: float
    prepin_ux_m_s: float
    prepin_uy_m_s: float
    t_on_s: float
    t_off_s: float
    dt_physical_s: float


@dataclass
class ProcessStats:
    order_idx: int
    group_name: str
    source_file: str
    case_id: int
    power_w: float
    speed_mm_s: float
    speed_m_s: float
    timesteps: int
    nodes: int
    dt_used_s: float
    q_max: float
    q_nonzero_ratio: float


def _extract_first_float(text: str, pattern: str, name: str) -> float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot find '{name}' in prepin with pattern: {pattern}")
    return float(m.group(1))


def _extract_indexed_floats(text: str, key: str) -> Dict[int, float]:
    matches = re.finditer(
        rf"{re.escape(key)}\((\d+)\)\s*=\s*([+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+\-]?\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    out: Dict[int, float] = {}
    for m in matches:
        out[int(m.group(1))] = float(m.group(2))
    return out


def parse_prepin(prepin_path: Path) -> PrepinMeta:
    text = prepin_path.read_text(encoding="utf-8", errors="ignore")

    beam_radius_m = _extract_first_float(text, r"rflbm\(1\)\s*=\s*([0-9Ee+\-\.]+)", "rflbm(1)")
    beam_depth_m = _extract_first_float(text, r"dlflbm\(1\)\s*=\s*([0-9Ee+\-\.]+)", "dlflbm(1)")
    x0_m = _extract_first_float(text, r"xb0lbm\(1\)\s*=\s*([0-9Ee+\-\.]+)", "xb0lbm(1)")
    y0_m = _extract_first_float(text, r"yb0lbm\(1\)\s*=\s*([0-9Ee+\-\.]+)", "yb0lbm(1)")

    prepin_ux_m_s = _extract_first_float(text, r"utlbm\(1,\s*1\)\s*=\s*([0-9Ee+\-\.]+)", "utlbm(1,1)")
    prepin_uy_m_s = _extract_first_float(text, r"vtlbm\(1,\s*1\)\s*=\s*([0-9Ee+\-\.]+)", "vtlbm(1,1)")
    dt_physical_s = _extract_first_float(text, r"tapltd\(1\)\s*=\s*([0-9Ee+\-\.]+)", "tapltd(1)")

    time_dict = _extract_indexed_floats(text, "timlbm")
    if 1 not in time_dict or 2 not in time_dict:
        raise ValueError("prepin missing timlbm(1) or timlbm(2), cannot determine laser active window.")
    t_on_s = time_dict[1]
    t_off_s = time_dict[2]
    if t_off_s <= t_on_s:
        raise ValueError(f"Invalid laser time window from prepin: t_on={t_on_s}, t_off={t_off_s}")

    if beam_radius_m <= 0.0:
        raise ValueError(f"Invalid beam radius: {beam_radius_m}")
    if beam_depth_m <= 0.0:
        raise ValueError(f"Invalid beam depth: {beam_depth_m}")
    if dt_physical_s <= 0.0:
        raise ValueError(f"Invalid physical dt from prepin: {dt_physical_s}")

    return PrepinMeta(
        beam_radius_m=beam_radius_m,
        beam_depth_m=beam_depth_m,
        x0_m=x0_m,
        y0_m=y0_m,
        prepin_ux_m_s=prepin_ux_m_s,
        prepin_uy_m_s=prepin_uy_m_s,
        t_on_s=t_on_s,
        t_off_s=t_off_s,
        dt_physical_s=dt_physical_s,
    )


def parse_case_from_filename(path: Path) -> CaseMeta:
    m = FILENAME_PATTERN.search(path.name)
    if not m:
        raise ValueError(f"Cannot parse case/power/speed from filename: {path.name}")
    case_id = int(m.group("case_id"))
    power_w = float(m.group("power_w"))
    speed_mm_s = float(m.group("speed_mm_s"))
    speed_m_s = speed_mm_s / 1000.0
    return CaseMeta(
        path=path,
        case_id=case_id,
        power_w=power_w,
        speed_mm_s=speed_mm_s,
        speed_m_s=speed_m_s,
    )


def list_input_cases(input_dir: Path) -> List[CaseMeta]:
    metas: List[CaseMeta] = []
    for p in sorted(input_dir.glob("*.h5")):
        name_l = p.name.lower()
        if name_l.endswith("_withq.h5"):
            continue
        if name_l.startswith("merged_"):
            continue
        try:
            metas.append(parse_case_from_filename(p))
        except ValueError:
            continue
    metas.sort(key=lambda m: (m.case_id, m.power_w, m.speed_mm_s, m.path.name))
    return metas


def compute_q_gaussian(
    pos_xy_m: np.ndarray,
    num_t: int,
    dt_s: float,
    power_w: float,
    speed_m_s: float,
    absorption: float,
    beam_radius_m: float,
    beam_depth_m: float,
    x0_m: float,
    y0_m: float,
    t_on_s: float,
    t_off_s: float,
    dir_unit_x: float,
    dir_unit_y: float,
) -> np.ndarray:
    if pos_xy_m.ndim != 2 or pos_xy_m.shape[1] != 2:
        raise ValueError(f"pos shape must be (n,2), got {pos_xy_m.shape}")
    if num_t <= 0:
        raise ValueError(f"num_t must be > 0, got {num_t}")
    if dt_s <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt_s}")
    if beam_radius_m <= 0.0 or beam_depth_m <= 0.0:
        raise ValueError(f"invalid beam geometry r={beam_radius_m}, d={beam_depth_m}")

    x = pos_xy_m[:, 0].astype(np.float64)
    y = pos_xy_m[:, 1].astype(np.float64)
    t = np.arange(num_t, dtype=np.float64) * float(dt_s)

    q = np.zeros((num_t, pos_xy_m.shape[0], 1), dtype=np.float32)
    active_idx = np.where((t >= t_on_s) & (t <= t_off_s))[0]
    if active_idx.size == 0:
        return q

    prefactor = (2.0 * float(absorption) * float(power_w)) / (math.pi * beam_radius_m * beam_radius_m)
    inv_r2 = 1.0 / (beam_radius_m * beam_radius_m)
    inv_depth = 1.0 / beam_depth_m

    for tidx in active_idx:
        tau = t[tidx] - t_on_s
        cx = x0_m + dir_unit_x * speed_m_s * tau
        cy = y0_m + dir_unit_y * speed_m_s * tau
        d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy)
        q_surface = prefactor * np.exp(-2.0 * d2 * inv_r2)
        q[tidx, :, 0] = (q_surface * inv_depth).astype(np.float32)
    return q


def write_case_h5(
    out_path: Path,
    pos: np.ndarray,
    t_data: np.ndarray,
    q_data: np.ndarray,
    dt_s: float,
    src_file_attrs: Dict[str, float],
    case_meta: CaseMeta,
    compression: str | None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("pos", data=pos, compression=compression)
        for k, v in src_file_attrs.items():
            f.attrs[k] = v
        g = f.create_group("0")
        g.create_dataset("T", data=t_data, compression=compression)
        g.create_dataset("Q", data=q_data, compression=compression)
        g.attrs["dt"] = float(dt_s)
        g.attrs["source_file"] = case_meta.path.name
        g.attrs["case_id"] = int(case_meta.case_id)
        g.attrs["power_W"] = float(case_meta.power_w)
        g.attrs["speed_mm_s"] = float(case_meta.speed_mm_s)
        g.attrs["speed_m_s"] = float(case_meta.speed_m_s)


def write_readme(
    readme_path: Path,
    merged_path: Path,
    prepin_path: Path,
    input_dir: Path,
    absorption: float,
    dt_source: str,
    prepin_meta: PrepinMeta,
    stats: List[ProcessStats],
    issues: List[str],
) -> None:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: List[str] = []
    lines.append("# LPBF merged HDF5 with generated non-zero Q")
    lines.append("")
    lines.append(f"- Generated at: `{now_str}`")
    lines.append(f"- Input directory: `{input_dir}`")
    lines.append(f"- Prepin file: `{prepin_path}`")
    lines.append(f"- Output merged file: `{merged_path}`")
    lines.append(f"- Heat source model: `moving 2D Gaussian -> volumetric Q=q''/d_eff`")
    lines.append(f"- Absorption (eta): `{absorption}`")
    lines.append(f"- dt source: `{dt_source}`")
    lines.append("")
    lines.append("## Merged file structure")
    lines.append("")
    lines.append("```text")
    lines.append(f"{merged_path.name}")
    lines.append("├── pos : [n, 2]")
    lines.append("├── 0")
    lines.append("│   ├── T : [t, n, 1]")
    lines.append("│   ├── Q : [t, n, 1]")
    lines.append("│   └── attrs: dt, source_file, case_id, power_W, speed_mm_s, speed_m_s")
    lines.append("├── 1")
    lines.append("│   └── ...")
    lines.append("└── ...")
    lines.append("```")
    lines.append("")
    lines.append("## Processing order and PV mapping")
    lines.append("")
    lines.append("| order | merged_group | source_file | case_id | P (W) | V (mm/s) | V (m/s) | timesteps | nodes | dt_used (s) | Q_max | Q_nonzero_ratio |")
    lines.append("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in stats:
        lines.append(
            f"| {s.order_idx} | {s.group_name} | {s.source_file} | {s.case_id} | "
            f"{s.power_w:.0f} | {s.speed_mm_s:.0f} | {s.speed_m_s:.6f} | "
            f"{s.timesteps} | {s.nodes} | {s.dt_used_s:.6e} | {s.q_max:.6e} | {s.q_nonzero_ratio:.6f} |"
        )
    lines.append("")
    lines.append("## Parameters parsed from prepin")
    lines.append("")
    lines.append("| name | value |")
    lines.append("|---|---:|")
    lines.append(f"| beam_radius_m (rflbm) | {prepin_meta.beam_radius_m:.6e} |")
    lines.append(f"| beam_depth_m (dlflbm) | {prepin_meta.beam_depth_m:.6e} |")
    lines.append(f"| x0_m (xb0lbm) | {prepin_meta.x0_m:.6e} |")
    lines.append(f"| y0_m (yb0lbm) | {prepin_meta.y0_m:.6e} |")
    lines.append(f"| prepin_ux_m_s (utlbm) | {prepin_meta.prepin_ux_m_s:.6e} |")
    lines.append(f"| prepin_uy_m_s (vtlbm) | {prepin_meta.prepin_uy_m_s:.6e} |")
    lines.append(f"| t_on_s (timlbm(1)) | {prepin_meta.t_on_s:.6e} |")
    lines.append(f"| t_off_s (timlbm(2)) | {prepin_meta.t_off_s:.6e} |")
    lines.append(f"| dt_physical_s (tapltd(1)) | {prepin_meta.dt_physical_s:.6e} |")
    lines.append("")
    lines.append("## Issues and limitations (explicit)")
    lines.append("")
    for idx, issue in enumerate(issues, start=1):
        lines.append(f"{idx}. {issue}")
    lines.append("")

    readme_path.parent.mkdir(parents=True, exist_ok=True)
    readme_path.write_text("\n".join(lines), encoding="utf-8")


def normalize_direction(ux: float, uy: float) -> Tuple[float, float]:
    mag = math.hypot(ux, uy)
    if mag <= 1e-15:
        return (1.0, 0.0)
    return (ux / mag, uy / mag)


def run(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).resolve()
    prepin_path = Path(args.prepin).resolve()
    output_merged = Path(args.output_merged).resolve()
    output_case_dir = Path(args.output_case_dir).resolve()
    readme_path = Path(args.readme_path).resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not prepin_path.exists():
        raise FileNotFoundError(f"Prepin file does not exist: {prepin_path}")
    if output_merged.exists() and (not args.overwrite):
        raise FileExistsError(f"Output merged file exists (use --overwrite): {output_merged}")

    prepin_meta = parse_prepin(prepin_path)
    dir_x, dir_y = normalize_direction(prepin_meta.prepin_ux_m_s, prepin_meta.prepin_uy_m_s)

    cases = list_input_cases(input_dir)
    if not cases:
        raise RuntimeError(f"No valid input HDF5 files found in {input_dir}")

    print(f"[INFO] Found {len(cases)} valid case files.")
    print(f"[INFO] Absorption eta={args.absorption:.6f}")
    print(f"[INFO] dt source={args.dt_source}")
    print(f"[INFO] beam radius={prepin_meta.beam_radius_m:.6e} m, depth={prepin_meta.beam_depth_m:.6e} m")
    print(f"[INFO] laser active window=[{prepin_meta.t_on_s:.6e}, {prepin_meta.t_off_s:.6e}] s")
    print(f"[INFO] trajectory unit direction=({dir_x:.6f}, {dir_y:.6f}) from prepin utlbm/vtlbm")

    first_pos: np.ndarray | None = None
    merged_file_attrs: Dict[str, float] = {}
    stats_rows: List[ProcessStats] = []
    issues: List[str] = []

    output_merged.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_merged, "w") as merged_f:
        for order_idx, case in enumerate(cases):
            print(f"[INFO] Processing [{order_idx+1}/{len(cases)}] {case.path.name}")
            with h5py.File(case.path, "r") as src_f:
                if "pos" not in src_f:
                    raise KeyError(f"{case.path.name}: missing root dataset 'pos'")
                if "0" not in src_f:
                    raise KeyError(f"{case.path.name}: missing group '0'")
                src_g = src_f["0"]
                if "T" not in src_g:
                    raise KeyError(f"{case.path.name}: missing dataset '0/T'")

                pos = src_f["pos"][:]
                t_data = src_g["T"][:]
                if t_data.ndim != 3 or t_data.shape[2] != 1:
                    raise ValueError(f"{case.path.name}: T shape must be (t,n,1), got {t_data.shape}")
                if pos.ndim != 2 or pos.shape[1] != 2:
                    raise ValueError(f"{case.path.name}: pos shape must be (n,2), got {pos.shape}")
                if t_data.shape[1] != pos.shape[0]:
                    raise ValueError(
                        f"{case.path.name}: T node dim {t_data.shape[1]} does not match pos {pos.shape[0]}"
                    )

                dt_h5 = float(src_g.attrs.get("dt", 1.0))
                dt_used = prepin_meta.dt_physical_s if args.dt_source == "prepin" else dt_h5
                if dt_used <= 0.0:
                    raise ValueError(f"{case.path.name}: invalid dt_used={dt_used}")

                q_data = compute_q_gaussian(
                    pos_xy_m=pos,
                    num_t=t_data.shape[0],
                    dt_s=dt_used,
                    power_w=case.power_w,
                    speed_m_s=case.speed_m_s,
                    absorption=args.absorption,
                    beam_radius_m=prepin_meta.beam_radius_m,
                    beam_depth_m=prepin_meta.beam_depth_m,
                    x0_m=prepin_meta.x0_m,
                    y0_m=prepin_meta.y0_m,
                    t_on_s=prepin_meta.t_on_s,
                    t_off_s=prepin_meta.t_off_s,
                    dir_unit_x=dir_x,
                    dir_unit_y=dir_y,
                )

                src_file_attrs = {k: src_f.attrs[k] for k in src_f.attrs.keys()}

            if first_pos is None:
                first_pos = pos
                merged_f.create_dataset("pos", data=first_pos, compression=args.compression)
                merged_file_attrs = dict(src_file_attrs)
                for k, v in merged_file_attrs.items():
                    merged_f.attrs[k] = v
                merged_f.attrs["q_model"] = "moving_2d_gaussian_surface_flux_div_depth"
                merged_f.attrs["absorption_eta"] = float(args.absorption)
                merged_f.attrs["beam_radius_m"] = float(prepin_meta.beam_radius_m)
                merged_f.attrs["beam_depth_m"] = float(prepin_meta.beam_depth_m)
                merged_f.attrs["prepin_file"] = str(prepin_path)
                merged_f.attrs["dt_source"] = str(args.dt_source)
            else:
                if first_pos.shape != pos.shape or not np.allclose(first_pos, pos, atol=1e-12, rtol=0.0):
                    raise ValueError(f"{case.path.name}: pos mismatch against first case, cannot merge safely.")

            group_name = str(order_idx)
            dst_g = merged_f.create_group(group_name)
            dst_g.create_dataset("T", data=t_data, compression=args.compression)
            dst_g.create_dataset("Q", data=q_data, compression=args.compression)
            dst_g.attrs["dt"] = float(dt_used)
            dst_g.attrs["source_file"] = case.path.name
            dst_g.attrs["case_id"] = int(case.case_id)
            dst_g.attrs["power_W"] = float(case.power_w)
            dst_g.attrs["speed_mm_s"] = float(case.speed_mm_s)
            dst_g.attrs["speed_m_s"] = float(case.speed_m_s)

            if args.write_case_files:
                case_out = output_case_dir / f"{case.path.stem}_withQ.h5"
                write_case_h5(
                    out_path=case_out,
                    pos=pos,
                    t_data=t_data,
                    q_data=q_data,
                    dt_s=dt_used,
                    src_file_attrs=src_file_attrs,
                    case_meta=case,
                    compression=args.compression,
                )

            q_nonzero = float(np.count_nonzero(q_data)) / float(q_data.size)
            q_max = float(np.max(q_data))
            stats_rows.append(
                ProcessStats(
                    order_idx=order_idx,
                    group_name=group_name,
                    source_file=case.path.name,
                    case_id=case.case_id,
                    power_w=case.power_w,
                    speed_mm_s=case.speed_mm_s,
                    speed_m_s=case.speed_m_s,
                    timesteps=int(t_data.shape[0]),
                    nodes=int(t_data.shape[1]),
                    dt_used_s=float(dt_used),
                    q_max=q_max,
                    q_nonzero_ratio=q_nonzero,
                )
            )

            if q_max <= 0.0:
                issues.append(f"{case.path.name}: generated Q_max <= 0, check time window / trajectory settings.")
            if q_nonzero <= 0.0:
                issues.append(f"{case.path.name}: generated Q is all-zero.")

            if args.dt_source == "prepin" and abs(dt_h5 - prepin_meta.dt_physical_s) > 1e-12:
                issues.append(
                    f"{case.path.name}: source group dt={dt_h5:.6e} replaced by prepin dt={prepin_meta.dt_physical_s:.6e}."
                )

    if any(s.timesteps != stats_rows[0].timesteps for s in stats_rows):
        issues.append("Input files have different timestep counts (this is allowed but important for training split design).")

    if all(float(v) == 1.0 for v in merged_file_attrs.values()) and merged_file_attrs:
        issues.append("Input file-level attrs (kappa/rho/cp) are all 1.0; ensure training config overrides physical properties.")

    write_readme(
        readme_path=readme_path,
        merged_path=output_merged,
        prepin_path=prepin_path,
        input_dir=input_dir,
        absorption=args.absorption,
        dt_source=args.dt_source,
        prepin_meta=prepin_meta,
        stats=stats_rows,
        issues=issues if issues else ["No blocking issue found in generation stage."],
    )

    print(f"[INFO] Done. Merged file: {output_merged}")
    print(f"[INFO] README: {readme_path}")
    if args.write_case_files:
        print(f"[INFO] Case files with generated Q: {output_case_dir}")
    if issues:
        print("[WARN] Issues detected:")
        for i, issue in enumerate(issues, start=1):
            print(f"  {i}. {issue}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate non-zero Q and merge LPBF HDF5 files.")
    p.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing source single-case h5 files (e.g., hdf5_results).",
    )
    p.add_argument(
        "--prepin",
        required=True,
        help="Path to prepin template file with beam settings.",
    )
    p.add_argument(
        "--output-merged",
        required=True,
        help="Output merged h5 path.",
    )
    p.add_argument(
        "--output-case-dir",
        default="",
        help="Output directory for per-case *_withQ.h5 files; default is <input-dir>/withQ.",
    )
    p.add_argument(
        "--readme-path",
        default="",
        help="Output README path; default is <output-merged-dir>/README.md.",
    )
    p.add_argument(
        "--absorption",
        type=float,
        default=0.5,
        help="Laser absorption eta in [0,1].",
    )
    p.add_argument(
        "--dt-source",
        choices=["prepin", "h5"],
        default="prepin",
        help="Choose dt source for Q generation and output attrs.",
    )
    p.add_argument(
        "--compression",
        choices=["gzip", "lzf", "none"],
        default="none",
        help="HDF5 dataset compression.",
    )
    p.add_argument(
        "--write-case-files",
        action="store_true",
        help="Also write per-case *_withQ.h5 files.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output merged file if exists.",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not (0.0 <= args.absorption <= 1.0):
        raise ValueError(f"absorption must be in [0,1], got {args.absorption}")

    if args.compression == "none":
        args.compression = None

    if not args.output_case_dir:
        args.output_case_dir = str((Path(args.input_dir).resolve() / "withQ"))
    if not args.readme_path:
        args.readme_path = str((Path(args.output_merged).resolve().parent / "README.md"))

    try:
        return run(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
