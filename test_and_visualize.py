"""
LPBF 热场测试与可视化入口。

当前脚本支持两条主路径：
1. 标准单窗口测试：在每个测试窗口内部做自回归预测，并保存数值结果与可视化。
2. 长时间 rollout 测试：从指定 `start_window` 连续自回归预测多个时间步，并输出长时间窗口结果。

最常用参数：
- `--config`：测试所用 YAML 配置文件
- `--checkpoint`：要加载的 checkpoint 目录，通常优先使用 `...-val`
- `--output_name`：测试输出目录名；若不传，则自动按 `experiment__ckpt__timestamp` 命名
- `--no_visualize`：只做预测和统计，不生成图像

标准单窗口测试：
```bash
cd /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin

CUDA_VISIBLE_DEVICES=0 /home/zhq29/.conda/envs/py39_torch200/bin/python test_and_visualize.py \
  --config /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin/codex_generated/train_thermal_formal_lpbf_10tr_3val_3te_ts9_rerun_20260403_154433.yaml \
  --checkpoint /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin/logs/optuna_errors/train_thermal_formal_lpbf_10tr_3val_3te_ts9/rerun_20260403_154433/ckpts/ckpt-A113_lpbf_formal_10tr_3val_3te_ts9_rerun_20260403_154433-val \
  --save_format both \
  --visualize_windows 0 1 2 \
  --time_indices 0 3 6 9 \
  --output_name eval_standard_vis_rerun_20260403
```

长时间 rollout 测试：
```bash
cd /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin

CUDA_VISIBLE_DEVICES=0 /home/zhq29/.conda/envs/py39_torch200/bin/python test_and_visualize.py \
  --config /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin/codex_generated/train_thermal_formal_lpbf_10tr_3val_3te_ts9_rerun_20260403_154433.yaml \
  --checkpoint /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin/logs/optuna_errors/train_thermal_formal_lpbf_10tr_3val_3te_ts9/rerun_20260403_154433/ckpts/ckpt-A113_lpbf_formal_10tr_3val_3te_ts9_rerun_20260403_154433-val \
  --long_rollout \
  --rollout_steps 50 \
  --start_window 0 \
  --rollout_time_indices 9 19 29 39 49 \
  --output_name eval_long_rollout_vis_rerun_20260403
```

快速冒烟验证（不画图）：
```bash
cd /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin

CUDA_VISIBLE_DEVICES=0 /home/zhq29/.conda/envs/py39_torch200/bin/python test_and_visualize.py \
  --config /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin/codex_generated/train_thermal_formal_lpbf_10tr_3val_3te_ts9_rerun_20260403_154433.yaml \
  --checkpoint /data/zhq29/MAM-PhyGNN-main/MAM-PhyGNN-main-thin/logs/optuna_errors/train_thermal_formal_lpbf_10tr_3val_3te_ts9/rerun_20260403_154433/ckpts/ckpt-A113_lpbf_formal_10tr_3val_3te_ts9_rerun_20260403_154433-val \
  --long_rollout \
  --rollout_steps 50 \
  --start_window 0 \
  --no_visualize \
  --output_name eval_long_rollout_smoke_rerun_20260403
```

测试数据集覆盖：
- 可用 `--te_raw_data`、`--te_processed_file`、`--te_dataset_start`、
  `--te_dataset_used`、`--te_time_start`、`--te_time_used`、
  `--te_window_size`、`--data_root_dir` 临时覆盖 YAML 中的测试集配置。
- `--start_time_step` 已废弃，仅保留兼容；优先使用 `--start_window`。

输出目录规则：
- 所有测试结果保存到 `config['work_path']/test_results/`
- 若传入 `--output_name`，结果目录名就是该值
- 否则自动生成 `experiment_name__checkpoint_stem__timestamp`
- 输出目录内会保存原始结果、可视化图片、`test.log` 和 `test_summary.json`

相关说明：
- 训练与 rerun 路径规范：`configs/README.md`
- 数据生成链与当前 formal 数据集说明：`tools/data_generation/README.md`
- 当前 formal 数据集 split 说明：`formal_data/README_lpbf_formal_10tr_3val_3te_withQ.md`
"""
import argparse
import json
import time
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
from matplotlib.animation import FuncAnimation
from pathlib import Path
from tqdm import tqdm
import h5py

from torch_geometric.loader import DataLoader
from accelerate import Accelerator
from src.common.config import Config
from src.common.logger import Logger
from src.runtime.builders import build_dataset, build_model
from src.utils.utils import compute_armse
from enhanced_metrics import EnhancedThermalMetrics, MetricsReport

# Configure matplotlib - Unified font settings with Arial
# Font sizes are coordinated and enlarged for better readability
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial'],  # Priority: Arial font
    'font.size': 18,                # Default font size (enlarged from 10)
    'axes.titlesize': 18,           # Title font size (enlarged from 12)
    'axes.labelsize': 18,           # Axis label font size (enlarged from 10)
    'xtick.labelsize': 18,          # X-axis tick label font size (enlarged from 9)
    'ytick.labelsize': 18,          # Y-axis tick label font size (enlarged from 9)
    'legend.fontsize': 18,          # Legend font size (enlarged from 9)
    'figure.titlesize': 18,         # Figure title font size (enlarged from 14)
    'axes.unicode_minus': False,     # Keep existing setting
})


def get_rollout_step_ranges(config, start_window, rollout_steps):
    """Return sampled-step and raw-frame ranges for a window-aligned rollout."""
    window_size = config['te_window_size']
    time_start = config['te_time_start']
    time_stride = config.data.get('time_stride', 1)

    sampled_start = start_window * window_size
    sampled_end = sampled_start + rollout_steps - 1
    raw_start = time_start + sampled_start * time_stride
    raw_end = time_start + sampled_end * time_stride

    return {
        'sampled_start': sampled_start,
        'sampled_end': sampled_end,
        'raw_start': raw_start,
        'raw_end': raw_end,
    }


def resolve_test_output_dir(config, checkpoint_path, output_name=None):
    """Resolve and create the test output directory."""
    base_output_dir = Path(config['work_path']) / 'test_results'
    if output_name:
        folder_name = output_name
    else:
        exp_name = config['experiment_name']
        ckpt_stem = Path(checkpoint_path).stem
        if ckpt_stem.endswith('-val'):
            ckpt_role = 'val'
        elif ckpt_stem.endswith('-tr'):
            ckpt_role = 'tr'
        elif ckpt_stem.endswith('-test'):
            ckpt_role = 'test'
        else:
            ckpt_role = 'ckpt'
        timestamp = time.strftime('%Y%m%d-%H%M%S')
        folder_name = f"{exp_name}__{ckpt_role}__{timestamp}"
    output_dir = base_output_dir / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _to_jsonable(obj):
    """Convert common scientific Python objects to JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj


class DualLogger:
    """Mirror the same log message to stdout and a log file."""

    def __init__(self, name, file):
        self.console_logger = Logger(name)
        self.file_logger = Logger(name, file=file)

    def info(self, message):
        self.console_logger.info(message)
        self.file_logger.info(message)

    def warning(self, message):
        self.console_logger.warning(message)
        self.file_logger.warning(message)

    def error(self, message):
        self.console_logger.error(message)
        self.file_logger.error(message)


def resolve_long_rollout_start_window(args, config, logger=None):
    """Resolve the window-aligned rollout start while keeping deprecated CLI compatibility."""
    if args.start_time_step is None:
        return args.start_window

    start_window = args.start_time_step // config['te_window_size']
    if logger is not None:
        logger.warning(
            '--start_time_step is deprecated and only kept for compatibility. '
            'Please use --start_window instead.'
        )
        logger.warning(
            f'Converted deprecated --start_time_step={args.start_time_step} '
            f'to start_window={start_window}.'
        )
    return start_window


class ThermalTester:
    """Complete thermal prediction testing and visualization"""
    
    def __init__(self, config, checkpoint_path, device, output_name=None, output_dir=None, logger=None):
        self.config = config
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.output_name = output_name
        self.logger = logger
        
        # Visualization settings
        self.colorbar_shrink = 0.5  # colorbar长度比例(0-1)，统一控制所有图表
        
        # Read material thresholds from config if provided
        mat_solidus = self.config.data.get('material_solidus_K', 1515.0)
        mat_liquidus = self.config.data.get('material_liquidus_K', 1610.0)
        # 熔点截断阈值（用于后处理，默认使用material_liquidus_K以与训练时保持一致）
        self.melting_point_clamp = self.config.data.get('melting_point_clamp_K', mat_liquidus)
        # 环境温度下限（用于后处理，确保温度不低于环境温度）
        self.ambient_clamp = self.config.data.get('ambient_K', 300.0)
        # 保存材料阈值用于可视化
        self.mat_solidus = mat_solidus
        self.mat_liquidus = mat_liquidus
        
        # Create output directories (Scheme A: experiment__ckptstem__YYYYMMDD-HHMMSS)
        if output_dir is None:
            self.output_dir = resolve_test_output_dir(config, checkpoint_path, output_name)
        else:
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize enhanced metrics system (read material thresholds from config if provided)
        mat_vapor = self.config.data.get('material_vaporization_K', 3100.0)
        amb = self.config.data.get('ambient_K', 300.0)
        self.enhanced_metrics = EnhancedThermalMetrics(
            T_melt=mat_solidus,
            T_liquidus=mat_liquidus,
            T_vaporization=mat_vapor,
            T_ambient=amb
        )
        
        # Load model
        self.model = self._load_model()

    def _log_info(self, message):
        if self.logger is not None:
            self.logger.info(message)
        else:
            print(message)

    def _log_warning(self, message):
        if self.logger is not None:
            self.logger.warning(message)
        else:
            print(message)

    def save_test_summary(self, summary):
        summary_path = self.output_dir / 'test_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(_to_jsonable(summary), f, ensure_ascii=False, indent=2)
        self._log_info(f'Saved test summary to: {summary_path}')
        return summary_path

    def build_standard_summary(self, results, config_path, save_format='both', saved_files=None):
        summary = {
            'mode': 'standard',
            'config_path': config_path,
            'checkpoint_path': self.checkpoint_path,
            'output_dir': self.output_dir,
            'save_format': save_format,
            'num_windows': len(results['predictions']),
            'mean_mse': np.mean(results['metrics']['mse']) if results['metrics']['mse'] else None,
            'mean_armse': np.mean(results['metrics']['armse']) if results['metrics']['armse'] else None,
            'mean_inference_time_s': np.mean(results['times']) if results['times'] else None,
            'temperature_clamp': {
                'ambient_K': self.ambient_clamp,
                'melting_point_clamp_K': self.melting_point_clamp,
            },
        }
        if saved_files:
            summary['saved_files'] = saved_files

        valid_reports = [r for r in results['enhanced_reports'] if r is not None]
        if valid_reports:
            summary['enhanced_metrics'] = {
                'mean_r2': np.mean([r.basic_metrics['R2'] for r in valid_reports]),
                'mean_melt_pool_iou': np.mean([r.melt_pool_metrics['Melt_Pool_IoU'] for r in valid_reports]),
                'mean_phase_transition_accuracy': np.mean([r.thermal_metrics['Phase_Transition_Accuracy'] for r in valid_reports]),
                'mean_temporal_stability': np.mean([r.temporal_metrics['Temporal_Stability'] for r in valid_reports]),
            }
        return summary

    def build_long_rollout_summary(self, rollout_result, rollout_ranges, npz_path):
        rollout_steps = rollout_result['rollout_steps']
        inference_time = rollout_result.get('inference_time', 0.0)
        avg_time = (inference_time / rollout_steps) if rollout_steps > 0 else None
        throughput = (rollout_steps / inference_time) if inference_time and rollout_steps > 0 else None
        return {
            'mode': 'long_rollout',
            'checkpoint_path': self.checkpoint_path,
            'output_dir': self.output_dir,
            'saved_files': {
                'rollout_npz': npz_path,
            },
            'start_window': rollout_result['start_window'],
            'rollout_steps': rollout_steps,
            'sampled_step_range': {
                'start': rollout_ranges['sampled_start'],
                'end': rollout_ranges['sampled_end'],
            },
            'raw_time_step_range': {
                'start': rollout_ranges['raw_start'],
                'end': rollout_ranges['raw_end'],
            },
            'inference_time_s': inference_time,
            'avg_time_per_step_s': avg_time,
            'throughput_steps_per_second': throughput,
            'temperature_clamp': {
                'ambient_K': self.ambient_clamp,
                'melting_point_clamp_K': self.melting_point_clamp,
            },
        }
    
    def _clamp_temperature(self, T_pred):
        """
        将预测温度截断到物理合理范围内（环境温度到熔点）
        
        Args:
            T_pred: 预测温度 [t, n, 1] 或 [n, 1] 的tensor或numpy array
            
        Returns:
            截断后的温度
        """
        if isinstance(T_pred, torch.Tensor):
            return torch.clamp(T_pred, min=self.ambient_clamp, max=self.melting_point_clamp)
        else:
            return np.clip(T_pred, self.ambient_clamp, self.melting_point_clamp)
        
    def _load_model(self):
        """Load trained model from checkpoint"""
        model = build_model(self.config, self.device)
        
        # Load checkpoint
        accelerator = Accelerator()
        model = accelerator.prepare(model)
        if sum(p.numel() for p in model.parameters()) > 0:
            accelerator.load_state(input_dir=self.checkpoint_path)
        
        model.eval()
        return model
    
    def test(self, te_loader, logger):
        """Run inference and collect results (window-based)"""
        logger.info('Starting inference...')
        
        results = {
            'predictions': [],
            'targets': [],
            'positions': [],
            'metrics': {'mse': [], 'armse': []},
            'enhanced_reports': [],  # 存储增强指标报告
            'times': []
        }
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(te_loader, desc='Testing')):
                batch = batch.to(self.device)
                target = batch.y.transpose(0, 1)  # [t, n, 1]
                batch.y = target[0]
                
                # Inference
                t = target.shape[0]
                start_time = time.time()
                U_pred = self.model(batch, steps=t - 1)  # [t, n, 1]
                inference_time = time.time() - start_time
                
                # Select truth nodes
                target = torch.index_select(target, 1, batch.truth_index)
                pos = torch.index_select(batch.pos, 0, batch.truth_index)
                
                # Denormalize (convert to physical units)
                T_ref = getattr(batch, 'T_ref', None)
                L_ref = getattr(batch, 'L_ref', None)
                
                if T_ref is not None:
                    tref = T_ref
                    if tref.dim() == 2:
                        tref = tref.unsqueeze(0).expand(U_pred.shape[0], -1, -1)
                    U_pred_phys = U_pred * tref
                    target_phys = target * tref
                else:
                    U_pred_phys = U_pred
                    target_phys = target
                
                if L_ref is not None:
                    pos_phys = pos * L_ref
                else:
                    pos_phys = pos
                
                # Apply physical constraint: clamp temperature to physical bounds (both pred and target)
                clamped_pred_upper = (U_pred_phys > self.melting_point_clamp).sum().item()
                clamped_pred_lower = (U_pred_phys < self.ambient_clamp).sum().item()
                clamped_target_upper = (target_phys > self.melting_point_clamp).sum().item()
                clamped_target_lower = (target_phys < self.ambient_clamp).sum().item()
                U_pred_phys = self._clamp_temperature(U_pred_phys)
                target_phys = self._clamp_temperature(target_phys)
                
                # Compute basic metrics
                mse = F.mse_loss(U_pred_phys, target_phys).item()
                armse = compute_armse(U_pred_phys, target_phys)
                armse_value = armse[-1].item() if torch.is_tensor(armse[-1]) else armse[-1]
                
                # Compute enhanced metrics
                pred_np = U_pred_phys.cpu().numpy()
                target_np = target_phys.cpu().numpy()
                pos_np = pos_phys.cpu().numpy()
                
                try:
                    enhanced_report = self.enhanced_metrics.compute_all_metrics(
                        pred=pred_np,
                        target=target_np, 
                        positions=pos_np,
                        dt=self.config.data.get('dt_value', 1e-4)
                    )
                    # 不输出每个batch的详细信息，仅保留在最终摘要中
                    
                except Exception as e:
                    logger.warning(f'Enhanced metrics computation failed for batch {batch_idx}: {e}')
                    enhanced_report = None
                
                # Store results
                results['predictions'].append(pred_np)
                results['targets'].append(target_np)
                results['positions'].append(pos_np)
                results['metrics']['mse'].append(mse)
                results['metrics']['armse'].append(armse_value)
                results['enhanced_reports'].append(enhanced_report)
                results['times'].append(inference_time)
        
        # Summary
        logger.info(f"\nTest Summary:")
        logger.info(f"  Mean MSE: {np.mean(results['metrics']['mse']):.2e}")
        logger.info(f"  Mean ARMSE: {np.mean(results['metrics']['armse']):.3f}")
        logger.info(f"  Mean inference time: {np.mean(results['times']):.2f}s")
        logger.info(f"  Temperature clamped to [{self.ambient_clamp}K, {self.melting_point_clamp}K] (physical bounds for both pred and target)")
        
        # Enhanced metrics summary
        valid_reports = [r for r in results['enhanced_reports'] if r is not None]
        if valid_reports:
            logger.info(f"\nEnhanced Metrics Summary:")
            
            # 计算增强指标的平均值
            avg_r2 = np.mean([r.basic_metrics['R2'] for r in valid_reports])
            avg_melt_iou = np.mean([r.melt_pool_metrics['Melt_Pool_IoU'] for r in valid_reports])
            avg_phase_acc = np.mean([r.thermal_metrics['Phase_Transition_Accuracy'] for r in valid_reports])
            avg_temporal_stability = np.mean([r.temporal_metrics['Temporal_Stability'] for r in valid_reports])
            
            logger.info(f"  Mean R²: {avg_r2:.4f}")
            logger.info(f"  Mean Melt Pool IoU: {avg_melt_iou:.4f}")
            logger.info(f"  Mean Phase Transition Accuracy: {avg_phase_acc:.4f}")
            logger.info(f"  Mean Temporal Stability: {avg_temporal_stability:.4f}")
        
        return results
    
    def test_long_rollout(self, te_dataset, start_window=0, rollout_steps=100, logger=None):
        """
        Long-term rollout prediction (autoregressive without reset)
        
        Args:
            te_dataset: Test dataset
            start_window: Starting window index
            rollout_steps: Number of steps to predict continuously
            logger: Logger instance
            
        Returns:
            Dictionary with long-term prediction results
        """
        rollout_logger = logger or self.logger
        if rollout_logger:
            rollout_logger.info(f'Starting long-term rollout from window {start_window} for {rollout_steps} steps...')

        if start_window < 0 or start_window >= len(te_dataset):
            raise ValueError(
                f'start_window {start_window} is out of range for te_dataset of length {len(te_dataset)}'
            )
        
        # Get initial condition from start_window (use DataLoader for proper batching)
        from torch_geometric.loader import DataLoader
        temp_loader = DataLoader([te_dataset[start_window]], batch_size=1)
        batch = next(iter(temp_loader))
        batch = batch.to(self.device)
        
        # Get ground truth for comparison
        target_full = batch.y.transpose(0, 1)  # [window_size, n, 1]
        batch.y = target_full[0]  # Initial condition
        
        # Store initial q_seq if available
        original_q_seq = getattr(batch, 'q_seq', None)
        
        # Extend q_seq for long rollout if needed
        if original_q_seq is not None and rollout_steps > original_q_seq.shape[1]:
            # Need to load more windows for Q data
            if rollout_logger:
                rollout_logger.info(f'Loading extended Q sequence for {rollout_steps} steps...')
            
            # Calculate how many additional windows needed
            n_windows_needed = (rollout_steps // self.config['te_window_size']) + 1
            q_list = [original_q_seq]
            
            for i in range(1, n_windows_needed):
                window_idx = start_window + i
                if window_idx < len(te_dataset):
                    # Use DataLoader for proper batching
                    temp_loader = DataLoader([te_dataset[window_idx]], batch_size=1)
                    next_batch = next(iter(temp_loader))
                    if hasattr(next_batch, 'q_seq'):
                        # Move to same device as batch
                        q_list.append(next_batch.q_seq.to(self.device))
            
            # Concatenate Q sequences (all on same device now)
            batch.q_seq = torch.cat(q_list, dim=1)[:, :rollout_steps, :]
            if rollout_logger:
                rollout_logger.info(f'Extended q_seq shape: {batch.q_seq.shape}')

        if hasattr(batch, 'q_seq') and batch.q_seq.shape[1] < rollout_steps:
            raise ValueError(
                f'Heat source sequence is too short for rollout_steps={rollout_steps}: '
                f'only {batch.q_seq.shape[1]} steps are available from start_window={start_window}'
            )

        # Keep the heat-source cursor continuous across rollout chunks.
        if hasattr(batch, 'q_seq'):
            batch.q_step_idx = 0
        
        # Run long rollout (chunk-based to avoid memory issues)
        start_time = time.time()
        chunk_size = 10  # Predict in chunks of 10 steps
        U_pred_list = [batch.y.unsqueeze(0)]  # Start with initial condition
        
        with torch.no_grad():
            current_graph = batch
            for chunk_start in range(0, rollout_steps - 1, chunk_size):
                chunk_steps = min(chunk_size, rollout_steps - 1 - chunk_start)
                U_chunk = self.model(
                    current_graph,
                    steps=chunk_steps,
                    reset_q_step=False,
                )  # [chunk_steps+1, n, 1]
                U_pred_list.append(U_chunk[1:])  # Skip first (already have it)
                
                # Update current_graph for next chunk
                current_graph.y = U_chunk[-1]
                # Note: t_cursor is automatically updated by model during forward pass
        
        U_pred = torch.cat(U_pred_list, dim=0)  # [rollout_steps, n, 1]
        inference_time = time.time() - start_time
        
        # Get position
        pos = torch.index_select(batch.pos, 0, batch.truth_index)
        U_pred_selected = torch.index_select(U_pred, 1, batch.truth_index)
        
        # Denormalize
        T_ref = getattr(batch, 'T_ref', None)
        L_ref = getattr(batch, 'L_ref', None)
        
        if T_ref is not None:
            tref = T_ref
            if tref.dim() == 2:
                tref = tref.unsqueeze(0).expand(U_pred_selected.shape[0], -1, -1)
            U_pred_phys = U_pred_selected * tref
        else:
            U_pred_phys = U_pred_selected
        
        if L_ref is not None:
            pos_phys = pos * L_ref
        else:
            pos_phys = pos
        
        # Apply physical constraint: clamp temperature to melting point
        U_pred_phys = self._clamp_temperature(U_pred_phys)
        
        if rollout_logger:
            rollout_logger.info(f'Long rollout completed: {rollout_steps} steps in {inference_time:.2f}s')
            rollout_logger.info(f'Prediction shape: {U_pred_phys.shape}')
            # 统计被截断的点数
            if isinstance(U_pred_phys, torch.Tensor):
                clamped_upper = (U_pred_phys >= self.melting_point_clamp).sum().item()
                clamped_lower = (U_pred_phys <= self.ambient_clamp).sum().item()
                total_count = U_pred_phys.numel()
            else:
                clamped_upper = np.sum(U_pred_phys >= self.melting_point_clamp)
                clamped_lower = np.sum(U_pred_phys <= self.ambient_clamp)
                total_count = U_pred_phys.size
            if clamped_upper > 0 or clamped_lower > 0:
                rollout_logger.info(f'  Clamped {clamped_upper}/{total_count} points ({100*clamped_upper/total_count:.2f}%) to upper bound {self.melting_point_clamp}K')
                rollout_logger.info(f'  Clamped {clamped_lower}/{total_count} points ({100*clamped_lower/total_count:.2f}%) to lower bound {self.ambient_clamp}K')
        
        return {
            'prediction': U_pred_phys.cpu().numpy(),
            'position': pos_phys.cpu().numpy(),
            'rollout_steps': rollout_steps,
            'start_window': start_window,
            'inference_time': inference_time
        }
    
    def save_results(self, results, save_format='both'):
        """Save results to CSV and/or HDF5"""
        saved_files = {}

        # Save to CSV (for quick inspection)
        if save_format in ['csv', 'both']:
            csv_path = self.output_dir / 'predictions.csv'
            self._save_csv(results, csv_path)
            saved_files['predictions_csv'] = str(csv_path)
            self._log_info(f'Saved CSV to: {csv_path}')
        
        # Save to HDF5 (for complete data)
        if save_format in ['hdf5', 'both']:
            h5_path = self.output_dir / 'predictions.h5'
            self._save_hdf5(results, h5_path)
            saved_files['predictions_hdf5'] = str(h5_path)
            self._log_info(f'Saved HDF5 to: {h5_path}')

        return saved_files
    
    def _save_csv(self, results, csv_path):
        """Save predictions to CSV"""
        rows = []
        for traj_idx, (pred, pos) in enumerate(zip(results['predictions'], results['positions'])):
            t_steps, n_nodes, _ = pred.shape
            for t in range(t_steps):
                for n in range(n_nodes):
                    rows.append([
                        traj_idx, t, n,
                        pos[n, 0], pos[n, 1],
                        pred[t, n, 0]
                    ])
        
        data = np.array(rows)
        np.savetxt(csv_path, data, delimiter=',',
                  header='trajectory,time_step,node,x,y,T_pred',
                  comments='',
                  fmt=['%d', '%d', '%d', '%.6e', '%.6e', '%.6e'])
    
    def _save_hdf5(self, results, h5_path):
        """Save complete results to HDF5"""
        with h5py.File(h5_path, 'w') as f:
            for i, (pred, target, pos) in enumerate(zip(
                results['predictions'], 
                results['targets'],
                results['positions']
            )):
                grp = f.create_group(f'trajectory_{i}')
                grp.create_dataset('prediction', data=pred)
                grp.create_dataset('target', data=target)
                grp.create_dataset('position', data=pos)
                grp.attrs['mse'] = results['metrics']['mse'][i]
                grp.attrs['armse'] = results['metrics']['armse'][i]
                
                # 保存增强指标（如果可用）
                if i < len(results.get('enhanced_reports', [])) and results['enhanced_reports'][i] is not None:
                    report = results['enhanced_reports'][i]
                    enhanced_grp = grp.create_group('enhanced_metrics')
                    
                    # 保存各类指标
                    for key, value in report.basic_metrics.items():
                        enhanced_grp.attrs[f'basic_{key}'] = value
                    for key, value in report.thermal_metrics.items():
                        enhanced_grp.attrs[f'thermal_{key}'] = value
                    for key, value in report.physical_metrics.items():
                        enhanced_grp.attrs[f'physical_{key}'] = value
                    for key, value in report.melt_pool_metrics.items():
                        enhanced_grp.attrs[f'melt_pool_{key}'] = value
                    for key, value in report.temporal_metrics.items():
                        enhanced_grp.attrs[f'temporal_{key}'] = value
                    for key, value in report.spatial_metrics.items():
                        enhanced_grp.attrs[f'spatial_{key}'] = value
                    for key, value in report.statistical_metrics.items():
                        enhanced_grp.attrs[f'statistical_{key}'] = value
    

    def visualize(self, results, trajectory_idx=0, time_indices=None, num_frames=4):
        """
        Create comprehensive visualizations
        
        Args:
            results: Test results dictionary
            trajectory_idx: Which trajectory to visualize
            time_indices: List of specific time indices to plot (e.g., [0, 5, 10, 15])
                         If None, automatically select num_frames evenly spaced
            num_frames: Number of frames to display (only used if time_indices is None)
        
        Examples:
            # Auto-select 4 evenly spaced frames
            tester.visualize(results, trajectory_idx=0)
            
            # Auto-select 6 frames
            tester.visualize(results, trajectory_idx=0, num_frames=6)
            
            # Specific frames: initial, 1/4, 1/2, 3/4, final
            tester.visualize(results, trajectory_idx=0, time_indices=[0, 2, 5, 7, 9])
        """
        pred = results['predictions'][trajectory_idx]  # [t, n, 1]
        target = results['targets'][trajectory_idx]
        pos = results['positions'][trajectory_idx]  # [n, 2]
        
        # 1. Temperature evolution comparison
        self._plot_temperature_evolution(pred, target, pos, trajectory_idx, 
                                        time_indices=time_indices, num_frames=num_frames)
        
        # 2. Error analysis
        self._plot_error_analysis(pred, target, pos, trajectory_idx)
        
        # 3. Melt pool analysis
        self._plot_melt_pool_analysis(pred, target, pos, trajectory_idx)
        
        # 4. Animation
        self._create_animation(pred, target, pos, trajectory_idx)
    
    def visualize_multi_window_step10(self, results, window_indices, target_step=9):
        """
        可视化多个窗口的指定时间步预测对比（多窗口第10帧预测）
        
        Args:
            results: 测试结果字典（包含所有窗口的预测）
            window_indices: 窗口索引列表，例如 [0, 10, 20, 50]
            target_step: 目标时间步（默认9，即第10帧）
        
        Examples:
            # 可视化窗口0, 10, 20, 50的第10帧预测对比
            tester.visualize_multi_window_step10(results, [0, 10, 20, 50], target_step=9)
        """
        # 验证窗口索引有效性
        total_windows = len(results['predictions'])
        valid_windows = [w for w in window_indices if 0 <= w < total_windows]
        
        if len(valid_windows) == 0:
            self._log_warning(f'No valid windows found in {window_indices}')
            return
        
        if len(valid_windows) < len(window_indices):
            invalid = set(window_indices) - set(valid_windows)
            self._log_warning(f'Invalid window indices {invalid} (valid range: 0-{total_windows-1})')
        
        # 提取每个窗口的指定时间步数据
        pred_list = []
        target_list = []
        pos_list = []
        window_labels = []
        
        for window_idx in valid_windows:
            pred_full = results['predictions'][window_idx]  # [t, n, 1]
            target_full = results['targets'][window_idx]    # [t, n, 1]
            pos = results['positions'][window_idx]           # [n, 2]
            
            # 验证target_step是否有效
            if target_step >= pred_full.shape[0]:
                self._log_warning(
                    f'Window {window_idx} has only {pred_full.shape[0]} steps, '
                    f'skipping (requested step {target_step})'
                )
                continue
            
            # 提取指定时间步
            pred_step = pred_full[target_step:target_step+1, :, :]  # [1, n, 1]
            target_step_data = target_full[target_step:target_step+1, :, :]  # [1, n, 1]
            
            pred_list.append(pred_step)
            target_list.append(target_step_data)
            pos_list.append(pos)
            window_labels.append(f'Window {window_idx}')
        
        if len(pred_list) == 0:
            self._log_warning('No valid data to visualize')
            return
        
        # 生成散点图
        self._plot_multi_window_step10(pred_list, target_list, pos_list, window_labels, target_step)
        
        # 生成等高线图
        self._plot_multi_window_step10_contour(pred_list, target_list, pos_list, window_labels, target_step)
    
    def _plot_multi_window_step10(self, pred_list, target_list, pos_list, window_labels, target_step):
        """
        绘制多个窗口指定时间步的散点图对比
        
        Args:
            pred_list: 预测数据列表，每个元素是 [1, n, 1]
            target_list: 真实数据列表，每个元素是 [1, n, 1]
            pos_list: 位置数据列表，每个元素是 [n, 2]
            window_labels: 窗口标签列表
            target_step: 目标时间步
        """
        n_windows = len(pred_list)
        
        # N行 x 2列布局（每个窗口一行，Prediction和Ground Truth并排）
        fig, axes = plt.subplots(n_windows, 2, figsize=(14, 5*n_windows))
        
        # 处理单行情况
        if n_windows == 1:
            axes = axes.reshape(1, -1)
        
        for i, (pred, target, pos, label) in enumerate(zip(pred_list, target_list, pos_list, window_labels)):
            # Prediction (左侧)
            sc1 = axes[i, 0].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                    c=pred[0, :, 0], cmap='coolwarm', s=20,
                                    vmin=300, vmax=self.melting_point_clamp)
            axes[i, 0].set_title(f'Prediction {label} (t={target_step})', fontweight='bold')
            axes[i, 0].set_xlabel('X [mm]')
            axes[i, 0].set_ylabel('Y [mm]')
            axes[i, 0].set_aspect('equal')
            axes[i, 0].grid(True, alpha=0.3, linestyle='--')
            plt.colorbar(sc1, ax=axes[i, 0], label='T [K]', shrink=self.colorbar_shrink * 0.5)
            
            # Target (右侧)
            sc2 = axes[i, 1].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                   c=target[0, :, 0], cmap='coolwarm', s=20,
                                   vmin=300, vmax=self.melting_point_clamp)
            axes[i, 1].set_title(f'Ground Truth {label} (t={target_step})', fontweight='bold')
            axes[i, 1].set_xlabel('X [mm]')
            axes[i, 1].set_ylabel('Y [mm]')
            axes[i, 1].set_aspect('equal')
            axes[i, 1].grid(True, alpha=0.3, linestyle='--')
            plt.colorbar(sc2, ax=axes[i, 1], label='T [K]', shrink=self.colorbar_shrink * 0.5)
        
        plt.tight_layout()
        save_path = self.output_dir / f'multi_window_step{target_step}_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved multi-window step{target_step} comparison: {save_path}')
    
    def _plot_multi_window_step10_contour(self, pred_list, target_list, pos_list, window_labels, target_step):
        """
        绘制多个窗口指定时间步的等高线图对比（需要scipy）
        
        Args:
            pred_list: 预测数据列表，每个元素是 [1, n, 1]
            target_list: 真实数据列表，每个元素是 [1, n, 1]
            pos_list: 位置数据列表，每个元素是 [n, 2]
            window_labels: 窗口标签列表
            target_step: 目标时间步
        """
        # Check if scipy is available
        try:
            from scipy.interpolate import griddata
        except ImportError:
            self._log_warning('scipy not available, skipping contour plots')
            return
        
        n_windows = len(pred_list)
        
        # N行 x 2列布局
        fig, axes = plt.subplots(n_windows, 2, figsize=(14, 5*n_windows))
        
        # 处理单行情况
        if n_windows == 1:
            axes = axes.reshape(1, -1)
        
        # Color normalization
        vmin, vmax = 300.0, self.melting_point_clamp
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        
        for i, (pred, target, pos, label) in enumerate(zip(pred_list, target_list, pos_list, window_labels)):
            # 确定网格范围（每个窗口可能有不同的空间范围）
            x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
            y_min, y_max = pos[:, 1].min(), pos[:, 1].max()
            
            # 创建网格
            grid_resolution = 100
            xi = np.linspace(x_min, x_max, grid_resolution)
            yi = np.linspace(y_min, y_max, grid_resolution)
            XI, YI = np.meshgrid(xi, yi)
            
            # Prediction contour (左侧)
            temp_pred = pred[0, :, 0]
            ZI_pred = griddata(pos, temp_pred, (XI, YI), method='linear')
            
            # Handle NaN values: use nearest neighbor interpolation for points outside convex hull
            if np.isnan(ZI_pred).any():
                nan_mask = np.isnan(ZI_pred)
                ZI_pred_nn = griddata(pos, temp_pred, (XI, YI), method='nearest')
                ZI_pred[nan_mask] = ZI_pred_nn[nan_mask]
            
            contour_pred = axes[i, 0].contourf(XI*1e3, YI*1e3, ZI_pred, levels=20,
                                               cmap='coolwarm', norm=norm)
            axes[i, 0].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3, c='black', s=1, alpha=0.3)
            axes[i, 0].set_title(f'Prediction {label} (t={target_step})', fontweight='bold')
            axes[i, 0].set_xlabel('X [mm]')
            axes[i, 0].set_ylabel('Y [mm]')
            axes[i, 0].set_aspect('equal')
            axes[i, 0].grid(True, alpha=0.3, linestyle='--')
            
            sm_pred = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
            sm_pred.set_array([])
            cbar_pred = plt.colorbar(sm_pred, ax=axes[i, 0], label='T [K]', shrink=self.colorbar_shrink * 0.5)
            
            # Target contour (右侧)
            temp_target = target[0, :, 0]
            ZI_target = griddata(pos, temp_target, (XI, YI), method='linear')
            
            # Handle NaN values: use nearest neighbor interpolation for points outside convex hull
            if np.isnan(ZI_target).any():
                nan_mask = np.isnan(ZI_target)
                ZI_target_nn = griddata(pos, temp_target, (XI, YI), method='nearest')
                ZI_target[nan_mask] = ZI_target_nn[nan_mask]
            
            contour_target = axes[i, 1].contourf(XI*1e3, YI*1e3, ZI_target, levels=20,
                                                 cmap='coolwarm', norm=norm)
            axes[i, 1].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3, c='black', s=1, alpha=0.3)
            axes[i, 1].set_title(f'Ground Truth {label} (t={target_step})', fontweight='bold')
            axes[i, 1].set_xlabel('X [mm]')
            axes[i, 1].set_ylabel('Y [mm]')
            axes[i, 1].set_aspect('equal')
            axes[i, 1].grid(True, alpha=0.3, linestyle='--')
            
            sm_target = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
            sm_target.set_array([])
            cbar_target = plt.colorbar(sm_target, ax=axes[i, 1], label='T [K]', shrink=self.colorbar_shrink * 0.5)
        
        plt.tight_layout()
        save_path = self.output_dir / f'multi_window_step{target_step}_comparison_contour.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved multi-window step{target_step} comparison (contour): {save_path}')
    
    def _plot_temperature_evolution(self, pred, target, pos, traj_idx, 
                                    time_indices=None, num_frames=4):
        """
        Plot temperature field evolution
        
        Args:
            pred: Prediction array [t, n, 1]
            target: Target array [t, n, 1]
            pos: Position array [n, 2]
            traj_idx: Trajectory index
            time_indices: List of specific time indices to plot (e.g., [0, 5, 10, 15])
                         If None, automatically select num_frames evenly spaced
            num_frames: Number of frames to display (only used if time_indices is None)
        """
        # Determine which time steps to plot
        if time_indices is not None:
            # Use user-specified indices
            time_steps = [t for t in time_indices if 0 <= t < pred.shape[0]]
            t_steps = len(time_steps)
        else:
            # Auto-select evenly spaced frames
            t_steps = min(num_frames, pred.shape[0])
            time_steps = np.linspace(0, pred.shape[0]-1, t_steps, dtype=int)
        
        fig, axes = plt.subplots(2, t_steps, figsize=(5*t_steps, 10))
        
        for i, t in enumerate(time_steps):
            # Prediction
            sc1 = axes[0, i].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3, 
                                    c=pred[t, :, 0], cmap='coolwarm', s=20, vmin=300, vmax=self.melting_point_clamp)
            axes[0, i].set_title(f'Prediction t={t}', fontweight='bold')
            axes[0, i].set_xlabel('X [mm]')
            axes[0, i].set_ylabel('Y [mm]')
            axes[0, i].set_aspect('equal')
            plt.colorbar(sc1, ax=axes[0, i], label='T [K]', shrink=self.colorbar_shrink * 0.5)
            
            # Target
            sc2 = axes[1, i].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                    c=target[t, :, 0], cmap='coolwarm', s=20, vmin=300, vmax=self.melting_point_clamp)
            axes[1, i].set_title(f'Ground Truth t={t}', fontweight='bold')
            axes[1, i].set_xlabel('X [mm]')
            axes[1, i].set_ylabel('Y [mm]')
            axes[1, i].set_aspect('equal')
            plt.colorbar(sc2, ax=axes[1, i], label='T [K]', shrink=self.colorbar_shrink * 0.5)
        
        plt.tight_layout()
        save_path = self.output_dir / f'temperature_evolution_traj{traj_idx}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved temperature evolution: {save_path}')
        
        # Also generate contour plots
        self._plot_temperature_evolution_contour(pred, target, pos, traj_idx, time_steps)
    
    def _plot_temperature_evolution_contour(self, pred, target, pos, traj_idx, time_steps):
        """
        Plot temperature field evolution using contour plots (requires scipy)
        
        Args:
            pred: Prediction array [t, n, 1]
            target: Target array [t, n, 1]
            pos: Position array [n, 2]
            traj_idx: Trajectory index
            time_steps: List of time step indices to plot
        """
        # Check if scipy is available
        try:
            from scipy.interpolate import griddata
        except ImportError:
            self._log_warning('scipy not available, skipping contour plots')
            return
        
        t_steps = len(time_steps)
        # 竖直布局：N行 x 2列（每个时间步一行，Prediction和Ground Truth并排）
        fig, axes = plt.subplots(t_steps, 2, figsize=(14, 5*t_steps))
        
        # 处理单行情况（t_steps=1时axes是一维数组）
        if t_steps == 1:
            axes = axes.reshape(1, -1)
        
        # Determine grid resolution and range
        x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
        y_min, y_max = pos[:, 1].min(), pos[:, 1].max()
        grid_resolution = 100
        xi = np.linspace(x_min, x_max, grid_resolution)
        yi = np.linspace(y_min, y_max, grid_resolution)
        XI, YI = np.meshgrid(xi, yi)
        
        # Color normalization
        vmin, vmax = 300.0, self.melting_point_clamp
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        
        for i, t in enumerate(time_steps):
            # Prediction contour (左侧)
            temp_pred = pred[t, :, 0]
            ZI_pred = griddata(pos, temp_pred, (XI, YI), method='linear')
            
            # Handle NaN values: use nearest neighbor interpolation for points outside convex hull
            if np.isnan(ZI_pred).any():
                nan_mask = np.isnan(ZI_pred)
                ZI_pred_nn = griddata(pos, temp_pred, (XI, YI), method='nearest')
                ZI_pred[nan_mask] = ZI_pred_nn[nan_mask]
            
            contour_pred = axes[i, 0].contourf(XI*1e3, YI*1e3, ZI_pred, levels=20, 
                                               cmap='coolwarm', norm=norm)
            axes[i, 0].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3, c='black', s=1, alpha=0.3)
            axes[i, 0].set_title(f'Prediction t={t}', fontweight='bold')
            axes[i, 0].set_xlabel('X [mm]')
            axes[i, 0].set_ylabel('Y [mm]')
            axes[i, 0].set_aspect('equal')
            axes[i, 0].grid(True, alpha=0.3, linestyle='--')
            
            sm_pred = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
            sm_pred.set_array([])
            cbar_pred = plt.colorbar(sm_pred, ax=axes[i, 0], label='T [K]', shrink=self.colorbar_shrink * 0.5)
            
            # Target contour (右侧)
            temp_target = target[t, :, 0]
            ZI_target = griddata(pos, temp_target, (XI, YI), method='linear')
            
            # Handle NaN values: use nearest neighbor interpolation for points outside convex hull
            if np.isnan(ZI_target).any():
                nan_mask = np.isnan(ZI_target)
                ZI_target_nn = griddata(pos, temp_target, (XI, YI), method='nearest')
                ZI_target[nan_mask] = ZI_target_nn[nan_mask]
            
            contour_target = axes[i, 1].contourf(XI*1e3, YI*1e3, ZI_target, levels=20,
                                                 cmap='coolwarm', norm=norm)
            axes[i, 1].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3, c='black', s=1, alpha=0.3)
            axes[i, 1].set_title(f'Ground Truth t={t}', fontweight='bold')
            axes[i, 1].set_xlabel('X [mm]')
            axes[i, 1].set_ylabel('Y [mm]')
            axes[i, 1].set_aspect('equal')
            axes[i, 1].grid(True, alpha=0.3, linestyle='--')
            
            sm_target = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
            sm_target.set_array([])
            cbar_target = plt.colorbar(sm_target, ax=axes[i, 1], label='T [K]', shrink=self.colorbar_shrink * 0.5)
        
        plt.tight_layout()
        save_path = self.output_dir / f'temperature_evolution_contour_traj{traj_idx}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved temperature evolution (contour): {save_path}')
    
    def _plot_error_analysis(self, pred, target, pos, traj_idx):
        """Plot error distribution and analysis"""
        error = pred - target  # [t, n, 1]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Error distribution over time
        error_mean = np.mean(np.abs(error), axis=1).squeeze()
        error_std = np.std(error, axis=1).squeeze()
        axes[0, 0].plot(error_mean, 'b-', linewidth=2, label='Mean |Error|')
        axes[0, 0].fill_between(range(len(error_mean)), 
                               error_mean - error_std, 
                               error_mean + error_std, 
                               alpha=0.3, label='±1 std')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('Temperature Error [K]')
        axes[0, 0].set_title('Error Evolution Over Time', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Spatial error distribution (last time step)
        t_final = -1
        sc = axes[0, 1].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                               c=error[t_final, :, 0], cmap='RdBu_r', s=20)
        axes[0, 1].set_title('Spatial Error Distribution (final step)', fontweight='bold')
        axes[0, 1].set_xlabel('X [mm]')
        axes[0, 1].set_ylabel('Y [mm]')
        axes[0, 1].set_aspect('equal')
        plt.colorbar(sc, ax=axes[0, 1], label='Error [K]', shrink=self.colorbar_shrink)
        
        # 3. Error histogram
        axes[1, 0].hist(error.flatten(), bins=50, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(0, color='r', linestyle='--', linewidth=2)
        axes[1, 0].set_xlabel('Temperature Error [K]')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title(f'Error Distribution (mean={error.mean():.2f}K, std={error.std():.2f}K)', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. Prediction vs Truth scatter
        axes[1, 1].scatter(target.flatten(), pred.flatten(), alpha=0.1, s=1)
        max_val = max(target.max(), pred.max())
        axes[1, 1].plot([300, max_val], [300, max_val], 'r--', linewidth=2, label='Perfect prediction')
        axes[1, 1].set_xlabel('Ground Truth [K]')
        axes[1, 1].set_ylabel('Prediction [K]')
        axes[1, 1].set_title('Prediction vs Truth', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / f'error_analysis_traj{traj_idx}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        self._log_info(f'Saved error analysis: {save_path}')
    
    def _plot_melt_pool_analysis(self, pred, target, pos, traj_idx, T_melt=1673.0):
        """Analyze melt pool characteristics"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Find time step with maximum melt pool
        melt_area = np.sum(pred[:, :, 0] > T_melt, axis=1)
        t_max_melt = np.argmax(melt_area)
        
        # Prediction melt pool
        pred_melt = pred[t_max_melt, :, 0] > T_melt
        axes[0].scatter(pos[~pred_melt, 0]*1e3, pos[~pred_melt, 1]*1e3, 
                       c='blue', s=10, alpha=0.3, label='Solid')
        axes[0].scatter(pos[pred_melt, 0]*1e3, pos[pred_melt, 1]*1e3,
                       c='red', s=20, label='Molten (predicted)')
        axes[0].set_title(f'Predicted Melt Pool (t={t_max_melt})', fontweight='bold')
        axes[0].set_xlabel('X [mm]')
        axes[0].set_ylabel('Y [mm]')
        axes[0].set_aspect('equal')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Target melt pool
        target_melt = target[t_max_melt, :, 0] > T_melt
        axes[1].scatter(pos[~target_melt, 0]*1e3, pos[~target_melt, 1]*1e3,
                       c='blue', s=10, alpha=0.3, label='Solid')
        axes[1].scatter(pos[target_melt, 0]*1e3, pos[target_melt, 1]*1e3,
                       c='red', s=20, label='Molten (truth)')
        axes[1].set_title(f'True Melt Pool (t={t_max_melt})', fontweight='bold')
        axes[1].set_xlabel('X [mm]')
        axes[1].set_ylabel('Y [mm]')
        axes[1].set_aspect('equal')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / f'melt_pool_analysis_traj{traj_idx}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        self._log_info(f'Saved melt pool analysis: {save_path}')
    
    def _create_animation(self, pred, target, pos, traj_idx, fps=10):
        """Create temperature evolution animation"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Create shared colorbar (outside update function so it persists)
        vmin, vmax = 300, self.melting_point_clamp
        sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        # Add colorbar to the right of the figure
        cbar = fig.colorbar(sm, ax=axes, label='T [K]', shrink=0.8, pad=0.02)
        
        def update(frame):
            for ax in axes:
                ax.clear()
            
            # Prediction
            sc1 = axes[0].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                 c=pred[frame, :, 0], cmap='coolwarm', s=20, 
                                 vmin=vmin, vmax=vmax)
            axes[0].set_title(f'Prediction (t={frame})', fontweight='bold')
            axes[0].set_xlabel('X [mm]')
            axes[0].set_ylabel('Y [mm]')
            axes[0].set_aspect('equal')
            
            # Target
            sc2 = axes[1].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                 c=target[frame, :, 0], cmap='coolwarm', s=20,
                                 vmin=vmin, vmax=vmax)
            axes[1].set_title(f'Ground Truth (t={frame})', fontweight='bold')
            axes[1].set_xlabel('X [mm]')
            axes[1].set_ylabel('Y [mm]')
            axes[1].set_aspect('equal')
            
            return [sc1, sc2]
        
        anim = FuncAnimation(fig, update, frames=pred.shape[0], 
                           interval=1000//fps, blit=True)
        
        save_path = self.output_dir / f'temperature_animation_traj{traj_idx}.gif'
        anim.save(save_path, writer='pillow', fps=fps, dpi=100)
        plt.close()
        self._log_info(f'Saved animation: {save_path}')
    
    def _visualize_long_rollout(self, rollout_result, te_dataset=None, time_indices=None, num_frames=6, config=None):
        """
        Visualize long-term rollout prediction with optional Ground Truth comparison
        
        Args:
            rollout_result: Dictionary with prediction results
            te_dataset: Test dataset (required for Ground Truth comparison)
            time_indices: List of specific time steps to visualize (e.g., [10, 30, 50, 80, 100])
                         If None, auto-selects num_frames evenly spaced steps
            num_frames: Number of frames to auto-select (only used if time_indices is None)
            config: Config object (needed for window_size)
        """
        pred = rollout_result['prediction']  # [t, n, 1]
        pos = rollout_result['position']     # [n, 2]
        start_window = rollout_result['start_window']
        rollout_steps = rollout_result['rollout_steps']
        window_size = config['te_window_size'] if config else 10
        time_stride = config.data.get('time_stride', 1) if config else 1
        time_start = config['te_time_start'] if config and 'te_time_start' in config.data else 0
        
        self._log_info(f'Visualizing long rollout: {rollout_steps} steps from window {start_window}')
        
        # Determine which time steps to visualize
        if time_indices is not None:
            # Use user-specified indices
            valid_indices = [t for t in time_indices if 0 <= t < rollout_steps]
            if len(valid_indices) == 0:
                self._log_warning(
                    f'No valid time indices in {time_indices} (valid range: 0-{rollout_steps-1})'
                )
                return
            if len(valid_indices) < len(time_indices):
                invalid = set(time_indices) - set(valid_indices)
                self._log_warning(
                    f'Invalid time indices {invalid} (valid range: 0-{rollout_steps-1})'
                )
            time_steps_to_plot = valid_indices
        else:
            # Auto-select evenly spaced frames
            num_frames = min(num_frames, rollout_steps)
            time_steps_to_plot = np.linspace(0, rollout_steps-1, num_frames, dtype=int).tolist()
        
        # Load Ground Truth data if dataset is provided
        target_data = None
        target_data_all_steps = None  # For GIF generation
        if te_dataset is not None:
            # Load ground truth for specific time steps (for comparison plots)
            target_data = self._load_ground_truth_for_rollout(
                te_dataset, start_window, rollout_steps, window_size, time_steps_to_plot
            )
            # Load ground truth for all rollout steps (for GIF generation)
            all_time_indices = list(range(rollout_steps))
            target_data_all_steps = self._load_ground_truth_for_rollout(
                te_dataset, start_window, rollout_steps, window_size, all_time_indices
            )
            # Check if we have any valid ground truth data loaded
            if target_data and len(target_data.get('targets', {})) == 0:
                self._log_warning('No valid ground truth data loaded. Will only show predictions.')
                target_data = None
                target_data_all_steps = None
        
        # Plot 1: Temperature evolution (select key frames)
        if target_data is not None and len(target_data.get('targets', {})) > 0:
            # Plot with Ground Truth comparison
            self._plot_long_rollout_comparison(
                pred, target_data, pos, start_window, rollout_steps, 
                time_steps_to_plot, window_size, time_start, time_stride
            )
        else:
            # Plot without Ground Truth (original behavior)
            n_frames = len(time_steps_to_plot)
            n_cols = min(3, n_frames)
            n_rows = (n_frames + n_cols - 1) // n_cols
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
            if n_frames == 1:
                axes = np.array([axes])
            axes = axes.flatten()
            
            for idx, t in enumerate(time_steps_to_plot):
                # 在rollout模式下，窗口是连续的，每个窗口跨越window_size*time_stride个原始帧
                actual_time = time_start + start_window * window_size * time_stride + t * time_stride
                sc = axes[idx].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                      c=pred[t, :, 0], cmap='coolwarm', s=20,
                                      vmin=300, vmax=self.melting_point_clamp)
                axes[idx].set_title(f'Long Rollout t={t} (actual step {actual_time})', fontweight='bold')
                axes[idx].set_xlabel('X [mm]')
                axes[idx].set_ylabel('Y [mm]')
                axes[idx].set_aspect('equal')
                plt.colorbar(sc, ax=axes[idx], label='T [K]', shrink=self.colorbar_shrink)
        
            # Hide unused subplots
            for idx in range(n_frames, len(axes)):
                axes[idx].axis('off')
        
        plt.tight_layout()
        save_path = self.output_dir / f'long_rollout_w{start_window}_s{rollout_steps}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved long rollout visualization: {save_path}')
        
        # Plot 2: Temperature evolution over time at selected points
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        # Select monitoring points (center and edges)
        center_idx = pred[:, :, 0].mean(axis=0).argmax()
        sample_indices = [0, len(pos)//4, len(pos)//2, 3*len(pos)//4, center_idx]
        
        for idx in sample_indices[:5]:  # Plot 5 points
            T_history = pred[:, idx, 0]
            ax.plot(range(rollout_steps), T_history, linewidth=2, 
                   label=f'Node {idx} at ({pos[idx,0]*1e3:.2f}, {pos[idx,1]*1e3:.2f})mm')
        
        # Use configured thresholds for IN718 (or defaults)
        solidus_K = self.mat_solidus
        liquidus_K = self.mat_liquidus
        ax.axhline(solidus_K, color='r', linestyle='--', linewidth=2, label=f'Solidus ({solidus_K:.0f}K)')
        ax.axhline(liquidus_K, color='orange', linestyle='--', linewidth=2, label=f'Liquidus ({liquidus_K:.0f}K)')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Temperature [K]')
        ax.set_title(f'Long Rollout: Temperature History at Selected Points', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / f'long_rollout_history_w{start_window}_s{rollout_steps}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        self._log_info(f'Saved temperature history: {save_path}')
        
        # Plot 3: Error analysis (if ground truth is available)
        if target_data_all_steps is not None and len(target_data_all_steps.get('targets', {})) > 0:
            self._plot_long_rollout_error_analysis(
                pred, target_data_all_steps, rollout_steps, start_window, window_size, time_stride, time_start
            )
        
        # Plot 4: Create combined GIF animation (Prediction + Ground Truth in 2 rows, 1 column)
        # Sample frames for animation (max 100 frames to avoid huge GIF)
        max_frames = min(100, rollout_steps)
        frame_indices = np.linspace(0, rollout_steps-1, max_frames, dtype=int)
        
        # Pre-calculate color range for consistency (clamp to melting point)
        vmin, vmax = 300, self.melting_point_clamp
        
        # Check if ground truth is available
        has_ground_truth = (target_data_all_steps is not None and 
                           len(target_data_all_steps.get('targets', {})) > 0)
        
        if has_ground_truth:
            # Create 2 rows x 1 column layout for combined GIF
            # Reduced height from 16 to 6 for more compact GIF
            fig, axes = plt.subplots(2, 1, figsize=(10, 6))
            ax_pred = axes[0]  # Top: Prediction
            ax_gt = axes[1]    # Bottom: Ground Truth
            
            # Adjust subplot spacing to reduce vertical gap and make room for colorbar
            plt.subplots_adjust(hspace=0.25, right=0.88)
            
            # Create shared colorbar for the entire figure
            # Use a ScalarMappable for the colorbar
            sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(vmin=vmin, vmax=vmax))
            sm.set_array([])
            # Add colorbar to the right side with reduced shrink (0.5 = 50% of axes height)
            # aspect=20 makes the colorbar thinner (width/height ratio)
            # This makes the colorbar shorter and thinner
            cbar = fig.colorbar(sm, ax=axes, label='T [K]', shrink=0.5, pad=0.02, aspect=20)
            
            def update_combined(frame_idx):
                # Clear both axes
                ax_pred.clear()
                ax_gt.clear()
                
                frame = frame_indices[frame_idx]
                actual_time = time_start + start_window * window_size * time_stride + frame * time_stride
                
                # Update Prediction (top subplot)
                sc_pred = ax_pred.scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                         c=pred[frame, :, 0], cmap='coolwarm', s=20,
                                         vmin=vmin, vmax=vmax)
                ax_pred.set_title(f'Prediction t={frame} (actual step {actual_time})', fontweight='bold')
                ax_pred.set_xlabel('X [mm]')
                ax_pred.set_ylabel('Y [mm]')
                ax_pred.set_aspect('equal')
                ax_pred.grid(True, alpha=0.3)
                
                # Update Ground Truth (bottom subplot)
                if frame in target_data_all_steps['targets']:
                    target_t = target_data_all_steps['targets'][frame]
                    pos_t = target_data_all_steps['positions'][frame]
                    
                    sc_gt = ax_gt.scatter(pos_t[:, 0]*1e3, pos_t[:, 1]*1e3,
                                         c=target_t[:, 0], cmap='coolwarm', s=20,
                                         vmin=vmin, vmax=vmax)
                    ax_gt.set_title(f'Ground Truth t={frame} (actual step {actual_time})', fontweight='bold')
                else:
                    # If ground truth not available for this frame, show placeholder
                    ax_gt.text(0.5, 0.5, f'Ground Truth\nnot available\nfor t={frame}', 
                             ha='center', va='center', transform=ax_gt.transAxes)
                    ax_gt.set_title(f'Ground Truth t={frame} (not available)', fontweight='bold')
                
                ax_gt.set_xlabel('X [mm]')
                ax_gt.set_ylabel('Y [mm]')
                ax_gt.set_aspect('equal')
                ax_gt.grid(True, alpha=0.3)
                
                # Return artists for animation (always return list)
                if frame in target_data_all_steps['targets']:
                    return [sc_pred, sc_gt]
                else:
                    return [sc_pred]
            
            # Create combined animation
            anim_combined = FuncAnimation(fig, update_combined, frames=len(frame_indices),
                                        interval=100, blit=False)
            
            gif_path_combined = self.output_dir / f'long_rollout_combined_w{start_window}_s{rollout_steps}.gif'
            anim_combined.save(gif_path_combined, writer='pillow', fps=10, dpi=80)
            plt.close()
            self._log_info(f'Saved combined long rollout animation (prediction + ground truth): {gif_path_combined}')
        else:
            # If no ground truth, create single GIF for prediction only
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # Create colorbar placeholder outside update function
        scatter_placeholder = ax.scatter([], [], c=[], cmap='coolwarm', 
                                        vmin=vmin, vmax=vmax)
        cbar = plt.colorbar(scatter_placeholder, ax=ax, label='T [K]', shrink=self.colorbar_shrink)
        
        def update(frame_idx):
            ax.clear()  # Clear only the scatter plot, not the figure
            frame = frame_indices[frame_idx]
            # 在rollout模式下，窗口是连续的，每个窗口跨越window_size*time_stride个原始帧
            actual_time = time_start + start_window * window_size * time_stride + frame * time_stride
            
            sc = ax.scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                           c=pred[frame, :, 0], cmap='coolwarm', s=20,
                           vmin=vmin, vmax=vmax)
            ax.set_title(f'Long Rollout t={frame} (actual step {actual_time})', fontweight='bold')
            ax.set_xlabel('X [mm]')
            ax.set_ylabel('Y [mm]')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            
            return [sc]
        
        # ✓ Use blit=False to avoid colorbar duplication issues
        anim = FuncAnimation(fig, update, frames=len(frame_indices),
                           interval=100, blit=False)
        
        gif_path = self.output_dir / f'long_rollout_w{start_window}_s{rollout_steps}.gif'
        anim.save(gif_path, writer='pillow', fps=10, dpi=80)
        plt.close()
        self._log_info(f'Saved long rollout animation (prediction only, no ground truth): {gif_path}')
    
    def _load_ground_truth_for_rollout(self, te_dataset, start_window, rollout_steps, window_size, time_indices):
        """
        Load Ground Truth data for specified time steps in long rollout
        
        Note: This method assumes rollout_mode=True (continuous non-overlapping windows).
        In rollout mode, windows are continuous:
        - Window 0: [0, 9, 18, ..., 81] (10 frames)
        - Window 1: [82, 91, 100, ..., 163] (10 frames)
        - Window 2: [164, 173, 182, ..., 245] (10 frames)
        
        So rollout step t directly maps to:
        - window_idx = start_window + (t // window_size)
        - time_in_window = t % window_size
        
        Args:
            te_dataset: Test dataset (must be created with rollout_mode=True)
            start_window: Starting window index
            rollout_steps: Total rollout steps
            window_size: Window size
            time_indices: List of time step indices to load (within rollout)
        
        Returns:
            Dictionary with 'targets' and 'positions' for specified time steps
        """
        from torch_geometric.loader import DataLoader
        
        target_dict = {}
        pos_dict = {}
        
        for t in time_indices:
            # Calculate which window this time step belongs to
            window_idx = start_window + (t // window_size)
            time_in_window = t % window_size
            
            if window_idx >= len(te_dataset):
                self._log_warning(
                    f'Time step {t} requires window {window_idx}, but dataset has only '
                    f'{len(te_dataset)} windows (0-{len(te_dataset)-1})'
                )
                self._log_warning(
                    'Hint: Reduce rollout_steps or start from an earlier window '
                    f'(e.g., window {start_window - (window_idx - len(te_dataset) + 1)})'
                )
                continue
            
            # Load the window data
            temp_loader = DataLoader([te_dataset[window_idx]], batch_size=1)
            batch = next(iter(temp_loader))
            batch = batch.to(self.device)
            
            # Get target data
            target_full = batch.y.transpose(0, 1)  # [window_size, n, 1]
            
            if time_in_window >= target_full.shape[0]:
                self._log_warning(
                    f'Time step {t} requires index {time_in_window} in window {window_idx}, '
                    f'but window has only {target_full.shape[0]} steps'
                )
                continue
            
            # Get position
            pos = torch.index_select(batch.pos, 0, batch.truth_index)
            
            # Denormalize
            T_ref = getattr(batch, 'T_ref', None)
            L_ref = getattr(batch, 'L_ref', None)
            
            target_step = target_full[time_in_window:time_in_window+1, :, :]  # [1, n, 1]
            target_selected = torch.index_select(target_step, 1, batch.truth_index)  # [1, n_selected, 1]
            
            if T_ref is not None:
                tref = T_ref
                if tref.dim() == 2:
                    tref = tref.unsqueeze(0)
                target_phys = target_selected * tref
            else:
                target_phys = target_selected
            
            if L_ref is not None:
                pos_phys = pos * L_ref
            else:
                pos_phys = pos
            
            # Apply physical constraint
            target_phys = self._clamp_temperature(target_phys)
            
            # Convert to numpy
            target_dict[t] = target_phys[0].cpu().numpy()  # [n, 1]
            pos_dict[t] = pos_phys.cpu().numpy()  # [n, 2]
        
        return {'targets': target_dict, 'positions': pos_dict}
    
    def _plot_long_rollout_comparison(self, pred, target_data, pos, start_window, rollout_steps, time_steps_to_plot, window_size, time_start, time_stride):
        """
        Plot long rollout prediction vs Ground Truth comparison
        
        Args:
            pred: Prediction array [rollout_steps, n, 1]
            target_data: Dictionary with 'targets' and 'positions' for each time step
            pos: Position array [n, 2] (from prediction)
            start_window: Starting window index
            rollout_steps: Total rollout steps
            time_steps_to_plot: List of time step indices to plot
            window_size: Window size
            time_start: Starting time index in raw data
            time_stride: Time stride for window generation
        """
        n_steps = len(time_steps_to_plot)
        
        # N行 x 2列布局（每个时间步一行，Prediction和Ground Truth并排）
        fig, axes = plt.subplots(n_steps, 2, figsize=(14, 5*n_steps))
        
        # 处理单行情况
        if n_steps == 1:
            axes = axes.reshape(1, -1)
        
        for i, t in enumerate(time_steps_to_plot):
            # 在rollout模式下，窗口是连续的，每个窗口跨越window_size*time_stride个原始帧
            actual_time = time_start + start_window * window_size * time_stride + t * time_stride
            
            # Prediction (左侧)
            sc1 = axes[i, 0].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3,
                                    c=pred[t, :, 0], cmap='coolwarm', s=20,
                                    vmin=300, vmax=self.melting_point_clamp)
            axes[i, 0].set_title(f'Prediction t={t} (actual step {actual_time})', fontweight='bold')
            axes[i, 0].set_xlabel('X [mm]')
            axes[i, 0].set_ylabel('Y [mm]')
            axes[i, 0].set_aspect('equal')
            axes[i, 0].grid(True, alpha=0.3, linestyle='--')
            plt.colorbar(sc1, ax=axes[i, 0], label='T [K]', shrink=self.colorbar_shrink)
            
            # Ground Truth (右侧)
            if t in target_data['targets']:
                target_t = target_data['targets'][t]
                pos_t = target_data['positions'][t]
                
                sc2 = axes[i, 1].scatter(pos_t[:, 0]*1e3, pos_t[:, 1]*1e3,
                                        c=target_t[:, 0], cmap='coolwarm', s=20,
                                        vmin=300, vmax=self.melting_point_clamp)
                axes[i, 1].set_title(f'Ground Truth t={t} (actual step {actual_time})', fontweight='bold')
                axes[i, 1].set_xlabel('X [mm]')
                axes[i, 1].set_ylabel('Y [mm]')
                axes[i, 1].set_aspect('equal')
                axes[i, 1].grid(True, alpha=0.3, linestyle='--')
                plt.colorbar(sc2, ax=axes[i, 1], label='T [K]', shrink=self.colorbar_shrink)
            else:
                axes[i, 1].text(0.5, 0.5, f'Ground Truth\nnot available\nfor t={t}', 
                               ha='center', va='center', transform=axes[i, 1].transAxes)
                axes[i, 1].set_title(f'Ground Truth t={t} (not available)', fontweight='bold')
        
        plt.tight_layout()
        save_path = self.output_dir / f'long_rollout_comparison_w{start_window}_s{rollout_steps}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved long rollout comparison: {save_path}')
        
        # Also generate contour plots
        self._plot_long_rollout_comparison_contour(
            pred, target_data, pos, start_window, rollout_steps, time_steps_to_plot, window_size, time_start, time_stride
        )
    
    def _plot_long_rollout_comparison_contour(self, pred, target_data, pos, start_window, rollout_steps, time_steps_to_plot, window_size, time_start, time_stride):
        """
        Plot long rollout prediction vs Ground Truth comparison using contour plots
        
        Args:
            pred: Prediction array [rollout_steps, n, 1]
            target_data: Dictionary with 'targets' and 'positions' for each time step
            pos: Position array [n, 2] (from prediction)
            start_window: Starting window index
            rollout_steps: Total rollout steps
            time_steps_to_plot: List of time step indices to plot
            window_size: Window size
            time_start: Starting time index in raw data
            time_stride: Time stride for window generation
        """
        # Check if scipy is available
        try:
            from scipy.interpolate import griddata
        except ImportError:
            self._log_warning('scipy not available, skipping contour plots')
            return
        
        n_steps = len(time_steps_to_plot)
        
        # N行 x 2列布局
        fig, axes = plt.subplots(n_steps, 2, figsize=(14, 5*n_steps))
        
        # 处理单行情况
        if n_steps == 1:
            axes = axes.reshape(1, -1)
        
        # Color normalization
        vmin, vmax = 300.0, self.melting_point_clamp
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        
        for i, t in enumerate(time_steps_to_plot):
            # 在rollout模式下，窗口是连续的，每个窗口跨越window_size*time_stride个原始帧
            actual_time = time_start + start_window * window_size * time_stride + t * time_stride
            
            # Prediction contour (左侧)
            temp_pred = pred[t, :, 0]
            x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
            y_min, y_max = pos[:, 1].min(), pos[:, 1].max()
            
            grid_resolution = 100
            xi = np.linspace(x_min, x_max, grid_resolution)
            yi = np.linspace(y_min, y_max, grid_resolution)
            XI, YI = np.meshgrid(xi, yi)
            
            ZI_pred = griddata(pos, temp_pred, (XI, YI), method='linear')
            
            # Handle NaN values: use nearest neighbor interpolation for points outside convex hull
            if np.isnan(ZI_pred).any():
                nan_mask = np.isnan(ZI_pred)
                ZI_pred_nn = griddata(pos, temp_pred, (XI, YI), method='nearest')
                ZI_pred[nan_mask] = ZI_pred_nn[nan_mask]
            
            contour_pred = axes[i, 0].contourf(XI*1e3, YI*1e3, ZI_pred, levels=20,
                                               cmap='coolwarm', norm=norm)
            axes[i, 0].scatter(pos[:, 0]*1e3, pos[:, 1]*1e3, c='black', s=1, alpha=0.3)
            axes[i, 0].set_title(f'Prediction t={t} (actual step {actual_time})', fontweight='bold')
            axes[i, 0].set_xlabel('X [mm]')
            axes[i, 0].set_ylabel('Y [mm]')
            axes[i, 0].set_aspect('equal')
            axes[i, 0].grid(True, alpha=0.3, linestyle='--')
            
            sm_pred = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
            sm_pred.set_array([])
            # 等高线图的colorbar长度设为标准值的1/2
            cbar_pred = plt.colorbar(sm_pred, ax=axes[i, 0], label='T [K]', shrink=self.colorbar_shrink * 0.5)
            
            # Ground Truth contour (右侧)
            if t in target_data['targets']:
                target_t = target_data['targets'][t]
                pos_t = target_data['positions'][t]
                
                temp_target = target_t[:, 0]
                x_min_t, x_max_t = pos_t[:, 0].min(), pos_t[:, 0].max()
                y_min_t, y_max_t = pos_t[:, 1].min(), pos_t[:, 1].max()
                
                xi_t = np.linspace(x_min_t, x_max_t, grid_resolution)
                yi_t = np.linspace(y_min_t, y_max_t, grid_resolution)
                XI_t, YI_t = np.meshgrid(xi_t, yi_t)
                
                ZI_target = griddata(pos_t, temp_target, (XI_t, YI_t), method='linear')
                
                # Handle NaN values: use nearest neighbor interpolation for points outside convex hull
                if np.isnan(ZI_target).any():
                    nan_mask = np.isnan(ZI_target)
                    ZI_target_nn = griddata(pos_t, temp_target, (XI_t, YI_t), method='nearest')
                    ZI_target[nan_mask] = ZI_target_nn[nan_mask]
                
                contour_target = axes[i, 1].contourf(XI_t*1e3, YI_t*1e3, ZI_target, levels=20,
                                                     cmap='coolwarm', norm=norm)
                axes[i, 1].scatter(pos_t[:, 0]*1e3, pos_t[:, 1]*1e3, c='black', s=1, alpha=0.3)
                axes[i, 1].set_title(f'Ground Truth t={t} (actual step {actual_time})', fontweight='bold')
                axes[i, 1].set_xlabel('X [mm]')
                axes[i, 1].set_ylabel('Y [mm]')
                axes[i, 1].set_aspect('equal')
                axes[i, 1].grid(True, alpha=0.3, linestyle='--')
                
                sm_target = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
                sm_target.set_array([])
                # 等高线图的colorbar长度设为标准值的1/2
                cbar_target = plt.colorbar(sm_target, ax=axes[i, 1], label='T [K]', shrink=self.colorbar_shrink * 0.5)
            else:
                axes[i, 1].text(0.5, 0.5, f'Ground Truth\nnot available\nfor t={t}', 
                               ha='center', va='center', transform=axes[i, 1].transAxes)
                axes[i, 1].set_title(f'Ground Truth t={t} (not available)', fontweight='bold')
        
        plt.tight_layout()
        save_path = self.output_dir / f'long_rollout_comparison_contour_w{start_window}_s{rollout_steps}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved long rollout comparison (contour): {save_path}')
    
    def _plot_long_rollout_error_analysis(self, pred, target_data, rollout_steps, start_window, window_size, time_stride, time_start):
        """
        长窗口预测误差分析
        
        分析内容：
        1. 误差统计量随时间变化（绝对误差和相对误差的均值、标准差、方差）
        2. RMSE随时间变化
        3. Pearson相关系数随时间变化
        4. 误差分布直方图
        5. 预测 vs 真实值散点图
        
        Args:
            pred: 预测数据 [rollout_steps, n, 1]
            target_data: Ground truth数据字典 {'targets': {t: [n, 1]}, 'positions': {t: [n, 2]}}
            rollout_steps: rollout步数
            start_window: 起始窗口索引
            window_size: 窗口大小
            time_stride: 时间步长
            time_start: 起始时间索引
        """
        # 1. 准备数据：对齐预测和真实值
        valid_steps = []  # rollout内部的step索引
        actual_steps = []  # 实际物理时间步
        pred_list = []
        target_list = []
        
        for t in range(rollout_steps):
            if t in target_data['targets']:
                pred_t = pred[t, :, 0]  # [n]
                target_t = target_data['targets'][t][:, 0]  # [n]
                # 确保节点数量一致
                if pred_t.shape[0] == target_t.shape[0]:
                    valid_steps.append(t)
                    # 计算actual step: 在rollout模式下，窗口是连续的，每个窗口跨越window_size*time_stride个原始帧
                    actual_time = time_start + start_window * window_size * time_stride + t * time_stride
                    actual_steps.append(actual_time)
                    pred_list.append(pred_t)
                    target_list.append(target_t)
                else:
                    self._log_warning(
                        f'Mismatch in node count at step {t}: pred={pred_t.shape[0]}, '
                        f'target={target_t.shape[0]}'
                    )
        
        if len(valid_steps) == 0:
            self._log_warning('No valid ground truth data for error analysis')
            return
        
        pred_aligned = np.array(pred_list)  # [valid_steps, n]
        target_aligned = np.array(target_list)  # [valid_steps, n]
        actual_steps = np.array(actual_steps)  # [valid_steps]
        
        # 2. 计算误差统计量
        # 绝对误差
        abs_error = np.abs(pred_aligned - target_aligned)  # [valid_steps, n]
        mean_abs_error = np.mean(abs_error, axis=1)  # [valid_steps]
        std_abs_error = np.std(abs_error, axis=1)  # [valid_steps]
        var_abs_error = np.var(abs_error, axis=1)  # [valid_steps]
        
        # 相对误差（避免除零）
        relative_error = np.abs(pred_aligned - target_aligned) / (target_aligned + 1e-6)  # [valid_steps, n]
        mean_rel_error = np.mean(relative_error, axis=1)  # [valid_steps]
        std_rel_error = np.std(relative_error, axis=1)  # [valid_steps]
        
        # RMSE
        rmse = np.sqrt(np.mean((pred_aligned - target_aligned)**2, axis=1))  # [valid_steps]
        
        # Pearson相关系数
        correlations = []
        for i in range(len(valid_steps)):
            pred_flat = pred_aligned[i].flatten()
            target_flat = target_aligned[i].flatten()
            if len(pred_flat) > 1 and np.std(pred_flat) > 0 and np.std(target_flat) > 0:
                corr = np.corrcoef(pred_flat, target_flat)[0, 1]
                correlations.append(corr)
            else:
                correlations.append(np.nan)
        correlations = np.array(correlations)
        valid_corr_indices = [i for i in range(len(actual_steps)) if not np.isnan(correlations[i])]
        valid_corr_actual_steps = actual_steps[valid_corr_indices]
        valid_corrs = correlations[valid_corr_indices]
        
        # 全局统计
        pred_global = pred_aligned.flatten()
        target_global = target_aligned.flatten()
        global_corr = np.corrcoef(pred_global, target_global)[0, 1] if len(pred_global) > 1 else np.nan
        global_rmse = np.sqrt(np.mean((pred_global - target_global)**2))
        global_mae = np.mean(np.abs(pred_global - target_global))
        
        # 3. 绘制图表
        # 3.1 主四宫格（不含 RMSE 和相关系数，避免挤在一起）
        # 维持宽高 14.12:8.66 的比例
        fig = plt.figure(figsize=(14.12, 8.66))
        
        # 图1: 绝对误差统计量随时间变化
        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(actual_steps, mean_abs_error, 'b-', linewidth=2, label='Mean Absolute Error')
        ax1.fill_between(actual_steps, 
                        mean_abs_error - std_abs_error, 
                        mean_abs_error + std_abs_error, 
                        alpha=0.3, label='±1 std')
        ax1.set_xlabel('Actual Time Step')
        ax1.set_ylabel('Absolute Error [K]')
        ax1.set_title('Absolute Error Statistics Over Time', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_locator(ticker.MaxNLocator(nbins=8))
        
        # 图2: 相对误差统计量随时间变化
        ax2 = plt.subplot(2, 2, 2)
        ax2.plot(actual_steps, mean_rel_error * 100, 'r-', linewidth=2, label='Mean Relative Error')
        ax2.fill_between(actual_steps, 
                         (mean_rel_error - std_rel_error) * 100, 
                         (mean_rel_error + std_rel_error) * 100, 
                         alpha=0.3, label='±1 std')
        ax2.set_xlabel('Actual Time Step')
        ax2.set_ylabel('Relative Error [%]')
        ax2.set_title('Relative Error Statistics Over Time', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_locator(ticker.MaxNLocator(nbins=8))
        
        # 图5: 误差分布直方图
        ax5 = plt.subplot(2, 2, 3)
        error_flat = (pred_aligned - target_aligned).flatten()
        ax5.hist(error_flat, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        ax5.axvline(0, color='r', linestyle='--', linewidth=2, label='Zero Error')
        ax5.axvline(np.mean(error_flat), color='b', linestyle='--', linewidth=2, 
                   label=f'Mean = {np.mean(error_flat):.2f} K')
        ax5.set_xlabel('Temperature Error [K]')
        ax5.set_ylabel('Frequency')
        ax5.set_title(f'Error Distribution (std={np.std(error_flat):.2f} K)', fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')
        ax5.yaxis.set_major_locator(ticker.MaxNLocator(nbins=8))
        
        # 图6: 预测 vs 真实值散点图（全局）
        ax6 = plt.subplot(2, 2, 4)
        # 采样以减少点数（如果数据太多）
        if len(pred_global) > 10000:
            sample_idx = np.random.choice(len(pred_global), 10000, replace=False)
            pred_sample = pred_global[sample_idx]
            target_sample = target_global[sample_idx]
        else:
            pred_sample = pred_global
            target_sample = target_global
        
        ax6.scatter(target_sample, pred_sample, alpha=0.1, s=1, c='blue')
        max_val = max(target_global.max(), pred_global.max())
        min_val = min(target_global.min(), pred_global.min())
        ax6.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
        ax6.set_xlabel('Ground Truth [K]')
        ax6.set_ylabel('Prediction [K]')
        ax6.set_title('Prediction vs Truth', fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.yaxis.set_major_locator(ticker.MaxNLocator(nbins=8))
        
        plt.tight_layout()
        save_path = self.output_dir / f'long_rollout_error_analysis_w{start_window}_s{rollout_steps}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        self._log_info(f'Saved long rollout error analysis: {save_path}')

        # 3.2 单独输出 RMSE（原图3）
        fig_rmse, ax_rmse = plt.subplots(figsize=(8, 5))
        ax_rmse.plot(actual_steps, rmse, 'g-', linewidth=2, label='RMSE')
        ax_rmse.axhline(global_rmse, color='g', linestyle='--', linewidth=1.5, 
                       label=f'Global RMSE = {global_rmse:.2f} K')
        ax_rmse.set_xlabel('Actual Time Step')
        ax_rmse.set_ylabel('RMSE [K]')
        ax_rmse.set_title('Root Mean Square Error Over Time', fontweight='bold')
        ax_rmse.legend()
        ax_rmse.grid(True, alpha=0.3)
        plt.tight_layout()
        save_rmse = self.output_dir / f'long_rollout_error_rmse_w{start_window}_s{rollout_steps}.png'
        plt.savefig(save_rmse, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig_rmse)
        self._log_info(f'Saved long rollout RMSE: {save_rmse}')

        # 3.3 单独输出 Pearson 相关系数（原图4）
        fig_corr, ax_corr = plt.subplots(figsize=(8, 5))
        if len(valid_corr_actual_steps) > 0:
            ax_corr.plot(valid_corr_actual_steps, valid_corrs, 'm-', linewidth=2, marker='o', markersize=4, label='Pearson Correlation')
            ax_corr.axhline(global_corr, color='m', linestyle='--', linewidth=1.5, 
                            label=f'Global Correlation = {global_corr:.4f}')
        ax_corr.set_xlabel('Actual Time Step')
        ax_corr.set_ylabel('Pearson Correlation Coefficient')
        ax_corr.set_title('Prediction-Target Correlation Over Time', fontweight='bold')
        ax_corr.set_ylim([-1, 1])
        ax_corr.legend()
        ax_corr.grid(True, alpha=0.3)
        plt.tight_layout()
        save_corr = self.output_dir / f'long_rollout_error_corr_w{start_window}_s{rollout_steps}.png'
        plt.savefig(save_corr, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig_corr)
        self._log_info(f'Saved long rollout correlation: {save_corr}')
        
        # 打印统计摘要
        self._log_info('Error Analysis Summary:')
        self._log_info(f'  Global RMSE: {global_rmse:.2f} K')
        self._log_info(f'  Global MAE: {global_mae:.2f} K')
        self._log_info(f'  Global Pearson Correlation: {global_corr:.4f}')
        self._log_info(
            f'  Mean Absolute Error (over time): {np.mean(mean_abs_error):.2f} ± '
            f'{np.std(mean_abs_error):.2f} K'
        )
        self._log_info(
            f'  Mean Relative Error (over time): {np.mean(mean_rel_error)*100:.2f} ± '
            f'{np.std(mean_rel_error)*100:.2f} %'
        )
        self._log_info(f'  Mean RMSE (over time): {np.mean(rmse):.2f} ± {np.std(rmse):.2f} K')
        if len(valid_corrs) > 0:
            self._log_info(
                f'  Mean Correlation (over time): {np.mean(valid_corrs):.4f} ± '
                f'{np.std(valid_corrs):.4f}'
            )


def main():
    parser = argparse.ArgumentParser(description='Test and visualize thermal predictions')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint directory')
    parser.add_argument('--save_format', type=str, default='both',
                       choices=['csv', 'hdf5', 'both'],
                       help='Output format for predictions')
    parser.add_argument('--time_indices', type=int, nargs='+', default=None,
                       help='Specific time indices to plot (e.g., --time_indices 0 2 5 9)')
    parser.add_argument('--num_frames', type=int, default=4,
                       help='Number of frames to display (if time_indices not specified)')
    parser.add_argument('--visualize_windows', type=int, nargs='+', default=[0],
                       help='Which windows to visualize (e.g., --visualize_windows 0 10 20)')
    parser.add_argument('--long_rollout', action='store_true',
                       help='Enable long-term autoregressive prediction (continuous rollout)')
    parser.add_argument('--rollout_steps', type=int, default=50,
                       help='Number of steps for long rollout (only used with --long_rollout)')
    parser.add_argument('--start_window', type=int, default=0,
                       help='Starting window for long rollout (default: 0)')
    parser.add_argument('--start_time_step', type=int, default=None,
                       help='Deprecated: use --start_window instead. Kept only for compatibility and converted by // te_window_size.')
    parser.add_argument('--output_name', type=str, default=None,
                       help='Custom name for output files (without extension)')
    parser.add_argument('--multi_window_step10', action='store_true',
                       help='Visualize step 10 predictions for multiple windows (requires --visualize_windows)')
    parser.add_argument('--target_step', type=int, default=9,
                       help='Target time step to visualize for multi-window comparison (default: 9, i.e., step 10)')
    parser.add_argument('--rollout_time_indices', type=int, nargs='+', default=None,
                       help='Specific time steps to visualize for long rollout comparison (e.g., --rollout_time_indices 10 30 50 80 100). If not specified, auto-selects evenly spaced steps.')
    parser.add_argument('--rollout_num_frames', type=int, default=6,
                       help='Number of frames to auto-select for long rollout visualization (only used if --rollout_time_indices not specified)')
    parser.add_argument('--no_visualize', action='store_true',
                       help='Disable all visualization operations (only perform prediction and time statistics)')
    
    # Test dataset override arguments (override YAML config)
    parser.add_argument('--te_raw_data', type=str, default=None,
                       help='Override test raw data file path (HDF5 file)')
    parser.add_argument('--te_processed_file', type=str, default=None,
                       help='Override test processed file name (.pt file)')
    parser.add_argument('--te_dataset_start', type=int, default=None,
                       help='Override test dataset start index')
    parser.add_argument('--te_dataset_used', type=int, default=None,
                       help='Override number of test datasets to use')
    parser.add_argument('--te_time_start', type=int, default=None,
                       help='Override test time start index')
    parser.add_argument('--te_time_used', type=int, default=None,
                       help='Override number of test time steps to use')
    parser.add_argument('--te_window_size', type=int, default=None,
                       help='Override test window size')
    parser.add_argument('--data_root_dir', type=str, default=None,
                       help='Override data root directory')
    
    args = parser.parse_args()
    
    # Load config
    config = Config(yaml_filename=args.config)
    
    output_dir = resolve_test_output_dir(config, args.checkpoint, args.output_name)
    log_file = output_dir / 'test.log'

    # Setup logger first (needed for override messages)
    logger = DualLogger('TEST', file=str(log_file))
    
    # Override test dataset config with command line arguments (if provided)
    # Priority: command line args > YAML config
    # Note: Config class only supports __getitem__, not __setitem__, so we modify config.data directly
    override_count = 0
    if args.te_raw_data is not None:
        config.data['te_raw_data'] = args.te_raw_data
        logger.info(f'[CONFIG OVERRIDE] te_raw_data: {args.te_raw_data}')
        override_count += 1
    if args.te_processed_file is not None:
        config.data['te_processed_file'] = args.te_processed_file
        logger.info(f'[CONFIG OVERRIDE] te_processed_file: {args.te_processed_file}')
        override_count += 1
    if args.te_dataset_start is not None:
        config.data['te_dataset_start'] = args.te_dataset_start
        logger.info(f'[CONFIG OVERRIDE] te_dataset_start: {args.te_dataset_start}')
        override_count += 1
    if args.te_dataset_used is not None:
        config.data['te_dataset_used'] = args.te_dataset_used
        logger.info(f'[CONFIG OVERRIDE] te_dataset_used: {args.te_dataset_used}')
        override_count += 1
    if args.te_time_start is not None:
        config.data['te_time_start'] = args.te_time_start
        logger.info(f'[CONFIG OVERRIDE] te_time_start: {args.te_time_start}')
        override_count += 1
    if args.te_time_used is not None:
        config.data['te_time_used'] = args.te_time_used
        logger.info(f'[CONFIG OVERRIDE] te_time_used: {args.te_time_used}')
        override_count += 1
    if args.te_window_size is not None:
        config.data['te_window_size'] = args.te_window_size
        logger.info(f'[CONFIG OVERRIDE] te_window_size: {args.te_window_size}')
        override_count += 1
    if args.data_root_dir is not None:
        config.data['data_root_dir'] = args.data_root_dir
        logger.info(f'[CONFIG OVERRIDE] data_root_dir: {args.data_root_dir}')
        override_count += 1
    
    if override_count > 0:
        logger.info(f'Total {override_count} test dataset config(s) overridden by command line arguments')
    
    # Setup accelerator
    accelerator = Accelerator()
    
    logger.info('Loading test dataset...')
    # 长时间rollout模式：使用连续不重叠窗口，确保时间步对应关系正确
    # 训练/标准测试模式：使用重叠采样窗口（保持与训练时一致）
    use_rollout_mode = args.long_rollout
    if use_rollout_mode:
        logger.info('Using ROLLOUT MODE: continuous non-overlapping windows for long-term prediction')
        # Rollout模式使用不同的processed_file，避免与训练模式冲突
        processed_file = config['te_processed_file']
        if processed_file and not processed_file.endswith('_rollout.pt'):
            # 自动添加_rollout后缀
            processed_file = processed_file.replace('.pt', '_rollout.pt')
            logger.info(f'Rollout mode: using processed file {processed_file} (separate from training mode)')
    else:
        processed_file = config['te_processed_file']
    
    te_dataset = build_dataset(
        config,
        'test',
        processed_file=processed_file,
        rollout_mode=use_rollout_mode,
    )
    
    te_loader = DataLoader(dataset=te_dataset, batch_size=1)
    
    # Create tester
    tester = ThermalTester(
        config,
        args.checkpoint,
        accelerator.device,
        args.output_name,
        output_dir=output_dir,
        logger=logger,
    )
    
    # Choose testing mode
    if args.long_rollout:
        # Long-term autoregressive prediction
        logger.info('='*60)
        logger.info('LONG ROLLOUT MODE')
        
        start_window = resolve_long_rollout_start_window(args, config, logger=logger)
        logger.info(f'Start window: {start_window}')

        rollout_ranges = get_rollout_step_ranges(
            config,
            start_window=start_window,
            rollout_steps=args.rollout_steps,
        )
        logger.info(
            f"Sampled rollout steps: {rollout_ranges['sampled_start']} to {rollout_ranges['sampled_end']}"
        )
        logger.info(
            f"Raw time steps: {rollout_ranges['raw_start']} to {rollout_ranges['raw_end']}"
        )

        logger.info(f'Rollout steps: {args.rollout_steps}')
        logger.info('Warning: Errors will accumulate over time!')
        logger.info('='*60)
        
        rollout_result = tester.test_long_rollout(
            te_dataset, 
            start_window=start_window,
            rollout_steps=args.rollout_steps,
            logger=logger
        )
        
        # Save long rollout result
        save_path = tester.output_dir / f'long_rollout_w{start_window}_s{args.rollout_steps}.npz'
        np.savez(save_path,
                prediction=rollout_result['prediction'],
                position=rollout_result['position'],
                rollout_steps=rollout_result['rollout_steps'],
                start_window=rollout_result['start_window'])
        logger.info(f'Long rollout saved to: {save_path}')
        summary = tester.build_long_rollout_summary(rollout_result, rollout_ranges, save_path)
        summary['config_path'] = args.config
        summary['saved_files']['test_log'] = str(log_file)
        tester.save_test_summary(summary)
        
        # Visualize long rollout (skip if --no_visualize is set)
        if not args.no_visualize:
            tester._visualize_long_rollout(
                rollout_result, 
                te_dataset=te_dataset,
                time_indices=args.rollout_time_indices,
                num_frames=args.rollout_num_frames,
                config=config
            )
        else:
            logger.info('Visualization skipped (--no_visualize flag set)')
        
        # Print detailed time statistics
        inference_time = rollout_result.get('inference_time', 0)
        rollout_steps = rollout_result.get('rollout_steps', args.rollout_steps)
        logger.info('='*60)
        logger.info('PREDICTION TIME STATISTICS')
        logger.info('='*60)
        logger.info(f'Total prediction steps: {rollout_steps}')
        logger.info(f'Total inference time: {inference_time:.4f} seconds')
        logger.info(f'Average time per step: {inference_time/rollout_steps:.6f} seconds')
        logger.info(f'Throughput: {rollout_steps/inference_time:.2f} steps/second')
        logger.info(f'Time per 100 steps: {(inference_time/rollout_steps)*100:.4f} seconds')
        logger.info('='*60)
    else:
        # Standard window-based testing
        logger.info('='*60)
        logger.info('STANDARD WINDOW MODE')
        logger.info(f'Testing with {config["te_window_size"]} step windows')
        logger.info('='*60)
        
        results = tester.test(te_loader, logger)
        
        # Save results
        saved_files = tester.save_results(results, save_format=args.save_format)
        saved_files['test_log'] = str(log_file)
        summary = tester.build_standard_summary(
            results,
            config_path=args.config,
            save_format=args.save_format,
            saved_files=saved_files,
        )
        tester.save_test_summary(summary)
        
        # Visualize multiple windows (skip if --no_visualize is set)
        if not args.no_visualize:
            logger.info('Creating visualizations...')
            total_windows = len(results['predictions'])
            
            # Multi-window step 10 comparison (if requested)
            if args.multi_window_step10:
                logger.info('='*60)
                logger.info('MULTI-WINDOW STEP 10 COMPARISON MODE')
                logger.info(f'Visualizing step {args.target_step} for windows: {args.visualize_windows}')
                logger.info('='*60)
                tester.visualize_multi_window_step10(
                    results, 
                    window_indices=args.visualize_windows,
                    target_step=args.target_step
                )
            else:
                # Standard single-window visualization (existing behavior)
                for window_idx in args.visualize_windows:
                    if 0 <= window_idx < total_windows:
                        tester.visualize(results, trajectory_idx=window_idx, 
                                        time_indices=args.time_indices, 
                                        num_frames=args.num_frames)
                    else:
                        logger.warning(f'Window {window_idx} out of range (0-{total_windows-1}), skipping...')
        else:
            logger.info('Visualization skipped (--no_visualize flag set)')
        
    
    logger.info('Testing complete!')
    logger.info(f'Results saved to: {tester.output_dir}')


if __name__ == '__main__':
    main()
