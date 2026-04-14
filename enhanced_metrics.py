"""
增强的热预测评估指标系统
Enhanced metrics system for thermal prediction evaluation

提供多维度的定量评估指标，包括：
- 基础统计指标
- 温度场特定指标  
- 物理意义指标
- 熔池相关指标
- 时空分析指标
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class MetricsReport:
    """评估指标报告"""
    basic_metrics: Dict[str, float]
    thermal_metrics: Dict[str, float] 
    physical_metrics: Dict[str, float]
    melt_pool_metrics: Dict[str, float]
    temporal_metrics: Dict[str, float]
    spatial_metrics: Dict[str, float]
    statistical_metrics: Dict[str, float]


class EnhancedThermalMetrics:
    """增强的热预测评估指标"""
    
    def __init__(self, 
                 T_melt: float = 1673.0,      # 固相线温度 [K]  
                 T_liquidus: float = 1723.0,  # 液相线温度 [K]
                 T_vaporization: float = 3100.0,  # 汽化温度 [K]
                 T_ambient: float = 300.0):   # 环境温度 [K]
        """
        Args:
            T_melt: 材料固相线温度
            T_liquidus: 材料液相线温度  
            T_vaporization: 材料汽化温度
            T_ambient: 环境温度
        """
        self.T_melt = T_melt
        self.T_liquidus = T_liquidus
        self.T_vaporization = T_vaporization
        self.T_ambient = T_ambient
    
    def compute_all_metrics(self, 
                          pred: np.ndarray, 
                          target: np.ndarray,
                          positions: np.ndarray,
                          dt: float = 1e-4) -> MetricsReport:
        """
        计算所有评估指标
        
        Args:
            pred: 预测温度场 [t, n, 1]
            target: 真实温度场 [t, n, 1]  
            positions: 节点位置 [n, 2]
            dt: 时间步长
            
        Returns:
            完整的指标报告
        """
        # 确保数据格式正确
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
        
        pred = pred.squeeze(-1)    # [t, n]
        target = target.squeeze(-1) # [t, n]
        
        # 计算各类指标
        basic_metrics = self._compute_basic_metrics(pred, target)
        thermal_metrics = self._compute_thermal_metrics(pred, target)
        physical_metrics = self._compute_physical_metrics(pred, target, positions, dt)
        melt_pool_metrics = self._compute_melt_pool_metrics(pred, target, positions)
        temporal_metrics = self._compute_temporal_metrics(pred, target)
        spatial_metrics = self._compute_spatial_metrics(pred, target, positions)
        statistical_metrics = self._compute_statistical_metrics(pred, target)
        
        return MetricsReport(
            basic_metrics=basic_metrics,
            thermal_metrics=thermal_metrics,
            physical_metrics=physical_metrics,
            melt_pool_metrics=melt_pool_metrics,
            temporal_metrics=temporal_metrics,
            spatial_metrics=spatial_metrics,
            statistical_metrics=statistical_metrics
        )
    
    def _compute_basic_metrics(self, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """计算基础统计指标"""
        error = pred - target
        
        return {
            'MSE': np.mean(error**2),
            'RMSE': np.sqrt(np.mean(error**2)),
            'MAE': np.mean(np.abs(error)),
            'MAPE': np.mean(np.abs(error / (target + 1e-8))) * 100,  # 百分比误差
            'R2': self._compute_r2(pred, target),
            'Correlation': np.corrcoef(pred.flatten(), target.flatten())[0, 1],
            'Max_Error': np.max(np.abs(error)),
            'Min_Error': np.min(error),
            'Mean_Error': np.mean(error),
            'Std_Error': np.std(error)
        }
    
    def _compute_thermal_metrics(self, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """计算热传导特定指标"""
        return {
            'Peak_Temp_Error': self._compute_peak_temperature_error(pred, target),
            'Cooling_Rate_Error': self._compute_cooling_rate_error(pred, target),
            'Heat_Gradient_Error': self._compute_heat_gradient_error(pred, target),
            'Temperature_Range_Error': self._compute_temperature_range_error(pred, target),
            'Thermal_Diffusion_Error': self._compute_thermal_diffusion_error(pred, target),
            'Phase_Transition_Accuracy': self._compute_phase_transition_accuracy(pred, target)
        }
    
    def _compute_physical_metrics(self, pred: np.ndarray, target: np.ndarray, 
                                positions: np.ndarray, dt: float) -> Dict[str, float]:
        """计算物理意义指标"""
        return {
            'Energy_Conservation_Error': self._compute_energy_conservation_error(pred, target),
            'Heat_Flux_Error': self._compute_heat_flux_error(pred, target, positions),
            'Temporal_Consistency': self._compute_temporal_consistency(pred, target, dt),
            'Spatial_Smoothness': self._compute_spatial_smoothness(pred, target, positions),
            'Boundary_Condition_Error': self._compute_boundary_condition_error(pred, target, positions)
        }
    
    def _compute_melt_pool_metrics(self, pred: np.ndarray, target: np.ndarray, 
                                 positions: np.ndarray) -> Dict[str, float]:
        """计算熔池相关指标"""
        # 熔池区域检测
        pred_melt = pred > self.T_melt
        target_melt = target > self.T_melt
        
        # 液相区域检测  
        pred_liquid = pred > self.T_liquidus
        target_liquid = target > self.T_liquidus
        
        return {
            'Melt_Pool_IoU': self._compute_iou(pred_melt, target_melt),
            'Melt_Pool_Dice': self._compute_dice(pred_melt, target_melt), 
            'Liquid_Pool_IoU': self._compute_iou(pred_liquid, target_liquid),
            'Melt_Pool_Size_Error': self._compute_melt_pool_size_error(pred, target),
            'Melt_Pool_Shape_Error': self._compute_melt_pool_shape_error(pred, target, positions),
            'Solidification_Front_Error': self._compute_solidification_front_error(pred, target, positions),
            'Keyhole_Detection_Accuracy': self._compute_keyhole_detection_accuracy(pred, target)
        }
    
    def _compute_temporal_metrics(self, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """计算时间相关指标"""
        t_steps = pred.shape[0]
        
        # 计算每个时间步的RMSE
        time_rmse = np.sqrt(np.mean((pred - target)**2, axis=1))
        
        return {
            'Early_Time_RMSE': np.mean(time_rmse[:t_steps//4]),      # 前25%时间
            'Mid_Time_RMSE': np.mean(time_rmse[t_steps//4:3*t_steps//4]),  # 中间50%时间
            'Late_Time_RMSE': np.mean(time_rmse[3*t_steps//4:]),     # 后25%时间
            'Temporal_Stability': 1.0 - np.std(time_rmse) / np.mean(time_rmse),  # 时间稳定性
            'Error_Growth_Rate': self._compute_error_growth_rate(pred, target),
            'Transient_Response_Error': self._compute_transient_response_error(pred, target)
        }
    
    def _compute_spatial_metrics(self, pred: np.ndarray, target: np.ndarray,
                               positions: np.ndarray) -> Dict[str, float]:
        """计算空间相关指标"""
        # 计算各区域误差
        center_mask = self._get_center_region_mask(positions)
        edge_mask = self._get_edge_region_mask(positions)
        
        center_rmse = np.sqrt(np.mean((pred[:, center_mask] - target[:, center_mask])**2))
        edge_rmse = np.sqrt(np.mean((pred[:, edge_mask] - target[:, edge_mask])**2))
        
        return {
            'Center_Region_RMSE': center_rmse,
            'Edge_Region_RMSE': edge_rmse,
            'Spatial_Uniformity': self._compute_spatial_uniformity(pred, target, positions),
            'Local_Consistency': self._compute_local_consistency(pred, target, positions),
            'Boundary_Accuracy': self._compute_boundary_accuracy(pred, target, positions)
        }
    
    def _compute_statistical_metrics(self, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """计算统计分析指标"""
        error = pred - target
        
        # Kolmogorov-Smirnov检验
        ks_stat, ks_pval = stats.ks_2samp(pred.flatten(), target.flatten())
        
        # Anderson-Darling检验 (检查残差是否服从正态分布)
        try:
            ad_stat, ad_crit_vals, ad_sig_level = stats.anderson(error.flatten())
            ad_normal = ad_stat < ad_crit_vals[2]  # 5%显著性水平
        except:
            ad_normal = False
        
        return {
            'Error_Skewness': stats.skew(error.flatten()),
            'Error_Kurtosis': stats.kurtosis(error.flatten()),
            'KS_Statistic': ks_stat,
            'KS_P_Value': ks_pval,
            'Distribution_Similarity': 1.0 - ks_stat,  # 分布相似性
            'Residual_Normality': float(ad_normal),     # 残差正态性
            'Prediction_Variance': np.var(pred),
            'Target_Variance': np.var(target),
            'Variance_Ratio': np.var(pred) / (np.var(target) + 1e-8)
        }
    
    # ============ 辅助计算方法 ============
    
    def _compute_r2(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算R²决定系数"""
        ss_res = np.sum((target - pred)**2)
        ss_tot = np.sum((target - np.mean(target))**2) 
        return 1 - (ss_res / (ss_tot + 1e-8))
    
    def _compute_peak_temperature_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算峰值温度误差"""
        pred_peak = np.max(pred, axis=1)  # 每个时间步的峰值
        target_peak = np.max(target, axis=1)
        return np.mean(np.abs(pred_peak - target_peak))
    
    def _compute_cooling_rate_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算冷却速率误差"""
        # 计算时间导数（冷却速率）
        pred_rate = np.diff(pred, axis=0)
        target_rate = np.diff(target, axis=0)
        return np.mean(np.abs(pred_rate - target_rate))
    
    def _compute_heat_gradient_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算热梯度误差（简化版本）"""
        # 计算空间梯度的近似
        pred_grad = np.std(pred, axis=1)   # 空间标准差作为梯度的代理
        target_grad = np.std(target, axis=1)
        return np.mean(np.abs(pred_grad - target_grad))
    
    def _compute_temperature_range_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算温度范围误差"""
        pred_range = np.max(pred, axis=1) - np.min(pred, axis=1)
        target_range = np.max(target, axis=1) - np.min(target, axis=1)
        return np.mean(np.abs(pred_range - target_range))
    
    def _compute_thermal_diffusion_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算热扩散误差"""
        # 使用温度变化的方差作为扩散的代理
        pred_diff = np.var(np.diff(pred, axis=0), axis=1)
        target_diff = np.var(np.diff(target, axis=0), axis=1)  
        return np.mean(np.abs(pred_diff - target_diff))
    
    def _compute_phase_transition_accuracy(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算相变预测准确性"""
        # 检测相变区域的预测准确性
        pred_transition = (pred > self.T_melt) & (pred < self.T_liquidus)
        target_transition = (target > self.T_melt) & (target < self.T_liquidus)
        
        # 计算相变区域的重叠度
        intersection = np.sum(pred_transition & target_transition)
        union = np.sum(pred_transition | target_transition)
        return intersection / (union + 1e-8)
    
    def _compute_energy_conservation_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算能量守恒误差"""
        # 总热量（温度积分）
        pred_energy = np.sum(pred, axis=1)
        target_energy = np.sum(target, axis=1)
        return np.mean(np.abs(pred_energy - target_energy))
    
    def _compute_heat_flux_error(self, pred: np.ndarray, target: np.ndarray, 
                               positions: np.ndarray) -> float:
        """计算热流密度误差（简化版本）"""
        # 使用相邻节点温度差作为热流的近似
        n_nodes = positions.shape[0]
        if n_nodes < 2:
            return 0.0
        
        # 计算最近邻温度差
        pred_flux = []
        target_flux = []
        
        for i in range(min(100, n_nodes)):  # 只采样部分节点以提高计算效率
            distances = np.sqrt(np.sum((positions - positions[i])**2, axis=1))
            nearest_idx = np.argsort(distances)[1]  # 最近邻（除自身外）
            
            pred_flux.append(np.mean(np.abs(pred[:, i] - pred[:, nearest_idx])))
            target_flux.append(np.mean(np.abs(target[:, i] - target[:, nearest_idx])))
        
        return np.mean(np.abs(np.array(pred_flux) - np.array(target_flux)))
    
    def _compute_temporal_consistency(self, pred: np.ndarray, target: np.ndarray, dt: float) -> float:
        """计算时间一致性"""
        # 计算相邻时间步的温度变化一致性
        pred_changes = np.abs(np.diff(pred, axis=0))
        target_changes = np.abs(np.diff(target, axis=0))
        
        # 计算变化模式的相关性
        consistency = []
        for i in range(pred_changes.shape[0]):
            corr = np.corrcoef(pred_changes[i], target_changes[i])[0, 1]
            if not np.isnan(corr):
                consistency.append(corr)
        
        return np.mean(consistency) if consistency else 0.0
    
    def _compute_spatial_smoothness(self, pred: np.ndarray, target: np.ndarray, 
                                  positions: np.ndarray) -> float:
        """计算空间平滑性"""
        # 计算空间变异系数
        pred_smoothness = np.mean([np.std(pred[t]) / (np.mean(pred[t]) + 1e-8) 
                                  for t in range(pred.shape[0])])
        target_smoothness = np.mean([np.std(target[t]) / (np.mean(target[t]) + 1e-8) 
                                   for t in range(target.shape[0])])
        
        return 1.0 - np.abs(pred_smoothness - target_smoothness)
    
    def _compute_boundary_condition_error(self, pred: np.ndarray, target: np.ndarray,
                                        positions: np.ndarray) -> float:
        """计算边界条件误差"""
        # 找到边界节点（距离边界最近的节点）
        boundary_mask = self._get_edge_region_mask(positions)
        
        if not np.any(boundary_mask):
            return 0.0
            
        boundary_error = np.mean(np.abs(pred[:, boundary_mask] - target[:, boundary_mask]))
        return boundary_error
    
    def _compute_iou(self, pred_mask: np.ndarray, target_mask: np.ndarray) -> float:
        """计算IoU（交并比）"""
        intersection = np.sum(pred_mask & target_mask)
        union = np.sum(pred_mask | target_mask)
        return intersection / (union + 1e-8)
    
    def _compute_dice(self, pred_mask: np.ndarray, target_mask: np.ndarray) -> float:
        """计算Dice系数"""
        intersection = np.sum(pred_mask & target_mask) 
        return 2 * intersection / (np.sum(pred_mask) + np.sum(target_mask) + 1e-8)
    
    def _compute_melt_pool_size_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算熔池大小误差"""
        pred_melt_size = np.sum(pred > self.T_melt, axis=1)
        target_melt_size = np.sum(target > self.T_melt, axis=1)
        return np.mean(np.abs(pred_melt_size - target_melt_size))
    
    def _compute_melt_pool_shape_error(self, pred: np.ndarray, target: np.ndarray,
                                     positions: np.ndarray) -> float:
        """计算熔池形状误差（简化版本）"""
        # 使用熔池区域的几何特征作为形状的代理
        shape_errors = []
        
        for t in range(pred.shape[0]):
            pred_melt = pred[t] > self.T_melt
            target_melt = target[t] > self.T_melt
            
            if np.sum(pred_melt) > 0 and np.sum(target_melt) > 0:
                # 计算熔池中心
                pred_center = np.mean(positions[pred_melt], axis=0)
                target_center = np.mean(positions[target_melt], axis=0)
                
                # 中心距离作为形状误差的代理
                shape_errors.append(np.linalg.norm(pred_center - target_center))
        
        return np.mean(shape_errors) if shape_errors else 0.0
    
    def _compute_solidification_front_error(self, pred: np.ndarray, target: np.ndarray,
                                          positions: np.ndarray) -> float:
        """计算凝固前沿误差"""
        # 检测相变边界
        front_errors = []
        
        for t in range(pred.shape[0]):
            # 找到接近熔点的节点
            pred_front = np.abs(pred[t] - self.T_melt) < 50  # 50K范围内
            target_front = np.abs(target[t] - self.T_melt) < 50
            
            # 计算前沿区域的重叠度
            if np.sum(pred_front) > 0 or np.sum(target_front) > 0:
                overlap = np.sum(pred_front & target_front)
                total = np.sum(pred_front | target_front)
                front_errors.append(1.0 - overlap / (total + 1e-8))
        
        return np.mean(front_errors) if front_errors else 0.0
    
    def _compute_keyhole_detection_accuracy(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算小孔检测准确性"""
        # 检测极高温区域（可能的小孔）
        pred_keyhole = pred > self.T_vaporization
        target_keyhole = target > self.T_vaporization
        
        # 计算检测准确率
        tp = np.sum(pred_keyhole & target_keyhole)
        fp = np.sum(pred_keyhole & ~target_keyhole) 
        fn = np.sum(~pred_keyhole & target_keyhole)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        return f1
    
    def _compute_error_growth_rate(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算误差增长率"""
        time_errors = np.sqrt(np.mean((pred - target)**2, axis=1))
        
        if len(time_errors) < 2:
            return 0.0
        
        # 拟合线性增长
        time_points = np.arange(len(time_errors))
        try:
            slope, _ = np.polyfit(time_points, time_errors, 1)
            return slope
        except:
            return 0.0
    
    def _compute_transient_response_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """计算瞬态响应误差"""
        # 计算温度变化率
        pred_rate = np.abs(np.diff(pred, axis=0))
        target_rate = np.abs(np.diff(target, axis=0))
        
        # 瞬态响应强度
        pred_transient = np.max(pred_rate, axis=0)
        target_transient = np.max(target_rate, axis=0)
        
        return np.mean(np.abs(pred_transient - target_transient))
    
    def _get_center_region_mask(self, positions: np.ndarray) -> np.ndarray:
        """获取中心区域掩码"""
        center = np.mean(positions, axis=0)
        distances = np.sqrt(np.sum((positions - center)**2, axis=1))
        radius_threshold = np.percentile(distances, 25)  # 中心25%区域
        return distances <= radius_threshold
    
    def _get_edge_region_mask(self, positions: np.ndarray) -> np.ndarray:
        """获取边缘区域掩码"""
        center = np.mean(positions, axis=0)
        distances = np.sqrt(np.sum((positions - center)**2, axis=1))
        radius_threshold = np.percentile(distances, 75)  # 边缘25%区域
        return distances >= radius_threshold
    
    def _compute_spatial_uniformity(self, pred: np.ndarray, target: np.ndarray,
                                  positions: np.ndarray) -> float:
        """计算空间均匀性"""
        # 计算预测和目标的空间分布一致性
        uniformity_scores = []
        
        for t in range(pred.shape[0]):
            # 计算温度分布的空间自相关
            pred_var = np.var(pred[t])
            target_var = np.var(target[t])
            
            uniformity = 1.0 - np.abs(pred_var - target_var) / (target_var + 1e-8)
            uniformity_scores.append(max(0.0, uniformity))
        
        return np.mean(uniformity_scores)
    
    def _compute_local_consistency(self, pred: np.ndarray, target: np.ndarray,
                                 positions: np.ndarray) -> float:
        """计算局部一致性"""
        # 采样部分节点计算局部一致性
        n_samples = min(50, positions.shape[0])
        sample_indices = np.random.choice(positions.shape[0], n_samples, replace=False)
        
        consistency_scores = []
        
        for idx in sample_indices:
            # 找到邻近节点
            distances = np.sqrt(np.sum((positions - positions[idx])**2, axis=1))
            neighbors = np.argsort(distances)[1:6]  # 5个最近邻
            
            # 计算局部相关性
            for t in range(pred.shape[0]):
                pred_local = pred[t, [idx] + list(neighbors)]
                target_local = target[t, [idx] + list(neighbors)]
                
                if len(pred_local) > 1:
                    corr = np.corrcoef(pred_local, target_local)[0, 1]
                    if not np.isnan(corr):
                        consistency_scores.append(corr)
        
        return np.mean(consistency_scores) if consistency_scores else 0.0
    
    def _compute_boundary_accuracy(self, pred: np.ndarray, target: np.ndarray,
                                 positions: np.ndarray) -> float:
        """计算边界精度"""
        boundary_mask = self._get_edge_region_mask(positions)
        
        if not np.any(boundary_mask):
            return 1.0
        
        boundary_rmse = np.sqrt(np.mean((pred[:, boundary_mask] - target[:, boundary_mask])**2))
        overall_rmse = np.sqrt(np.mean((pred - target)**2))
        
        # 边界精度：边界RMSE相对于整体RMSE的比值（越小越好，转换为越大越好）
        return 1.0 / (1.0 + boundary_rmse / (overall_rmse + 1e-8))


def create_metrics_summary_table(report: MetricsReport) -> str:
    """创建指标摘要表格"""
    
    summary = """
=== 热预测模型评估报告 ===

【基础统计指标】
MSE (均方误差): {:.2e}
RMSE (均方根误差): {:.2e} K
MAE (平均绝对误差): {:.2e} K  
MAPE (平均绝对百分比误差): {:.2f}%
R² (决定系数): {:.4f}
相关系数: {:.4f}
最大误差: {:.2e} K
误差标准差: {:.2e} K

【热传导特定指标】
峰值温度误差: {:.2e} K
冷却速率误差: {:.2e} K/s
热梯度误差: {:.2e} K
温度范围误差: {:.2e} K
热扩散误差: {:.2e}
相变预测准确性: {:.4f}

【物理意义指标】
能量守恒误差: {:.2e}
热流密度误差: {:.2e}
时间一致性: {:.4f}
空间平滑性: {:.4f}
边界条件误差: {:.2e} K

【熔池相关指标】
熔池IoU: {:.4f}
熔池Dice系数: {:.4f}
液相区IoU: {:.4f}
熔池大小误差: {:.2e}
熔池形状误差: {:.2e}
凝固前沿误差: {:.4f}
小孔检测F1: {:.4f}

【时间分析指标】
早期时间RMSE: {:.2e} K
中期时间RMSE: {:.2e} K
晚期时间RMSE: {:.2e} K
时间稳定性: {:.4f}
误差增长率: {:.2e}

【空间分析指标】
中心区域RMSE: {:.2e} K
边缘区域RMSE: {:.2e} K
空间均匀性: {:.4f}
局部一致性: {:.4f}
边界精度: {:.4f}

【统计分析指标】
误差偏度: {:.4f}
误差峰度: {:.4f}
KS统计量: {:.4f}
分布相似性: {:.4f}
残差正态性: {:.0f}
方差比: {:.4f}
""".format(
        # 基础指标
        report.basic_metrics['MSE'],
        report.basic_metrics['RMSE'], 
        report.basic_metrics['MAE'],
        report.basic_metrics['MAPE'],
        report.basic_metrics['R2'],
        report.basic_metrics['Correlation'],
        report.basic_metrics['Max_Error'],
        report.basic_metrics['Std_Error'],
        
        # 热传导指标
        report.thermal_metrics['Peak_Temp_Error'],
        report.thermal_metrics['Cooling_Rate_Error'],
        report.thermal_metrics['Heat_Gradient_Error'],
        report.thermal_metrics['Temperature_Range_Error'], 
        report.thermal_metrics['Thermal_Diffusion_Error'],
        report.thermal_metrics['Phase_Transition_Accuracy'],
        
        # 物理指标
        report.physical_metrics['Energy_Conservation_Error'],
        report.physical_metrics['Heat_Flux_Error'],
        report.physical_metrics['Temporal_Consistency'],
        report.physical_metrics['Spatial_Smoothness'],
        report.physical_metrics['Boundary_Condition_Error'],
        
        # 熔池指标
        report.melt_pool_metrics['Melt_Pool_IoU'],
        report.melt_pool_metrics['Melt_Pool_Dice'],
        report.melt_pool_metrics['Liquid_Pool_IoU'],
        report.melt_pool_metrics['Melt_Pool_Size_Error'],
        report.melt_pool_metrics['Melt_Pool_Shape_Error'],
        report.melt_pool_metrics['Solidification_Front_Error'],
        report.melt_pool_metrics['Keyhole_Detection_Accuracy'],
        
        # 时间指标
        report.temporal_metrics['Early_Time_RMSE'],
        report.temporal_metrics['Mid_Time_RMSE'],
        report.temporal_metrics['Late_Time_RMSE'],
        report.temporal_metrics['Temporal_Stability'],
        report.temporal_metrics['Error_Growth_Rate'],
        
        # 空间指标
        report.spatial_metrics['Center_Region_RMSE'],
        report.spatial_metrics['Edge_Region_RMSE'],
        report.spatial_metrics['Spatial_Uniformity'],
        report.spatial_metrics['Local_Consistency'],
        report.spatial_metrics['Boundary_Accuracy'],
        
        # 统计指标
        report.statistical_metrics['Error_Skewness'],
        report.statistical_metrics['Error_Kurtosis'],
        report.statistical_metrics['KS_Statistic'],
        report.statistical_metrics['Distribution_Similarity'],
        report.statistical_metrics['Residual_Normality'],
        report.statistical_metrics['Variance_Ratio']
    )
    
    return summary


def save_metrics_to_file(report: MetricsReport, filepath: str):
    """保存指标报告到文件"""
    import json
    
    def convert_numpy_types(obj):
        """转换numpy类型为JSON可序列化类型"""
        if isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        elif hasattr(obj, 'tolist'):  # numpy array (包括标量)
            return obj.tolist()
        elif hasattr(obj, 'item') and hasattr(obj, 'ndim') and obj.ndim == 0:  # numpy标量
            return obj.item()
        else:
            return obj
    
    # 将所有指标合并到一个字典
    all_metrics = {}
    all_metrics.update({f"basic_{k}": v for k, v in report.basic_metrics.items()})
    all_metrics.update({f"thermal_{k}": v for k, v in report.thermal_metrics.items()})
    all_metrics.update({f"physical_{k}": v for k, v in report.physical_metrics.items()})
    all_metrics.update({f"melt_pool_{k}": v for k, v in report.melt_pool_metrics.items()})
    all_metrics.update({f"temporal_{k}": v for k, v in report.temporal_metrics.items()})
    all_metrics.update({f"spatial_{k}": v for k, v in report.spatial_metrics.items()})
    all_metrics.update({f"statistical_{k}": v for k, v in report.statistical_metrics.items()})
    
    # 转换numpy类型
    json_safe_metrics = convert_numpy_types(all_metrics)
    
    # 保存JSON格式
    # filepath 可能是 Path 对象，统一转为字符串，再做替换
    filepath_str = str(filepath)
    json_file = filepath_str.replace('.txt', '.json')
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_safe_metrics, f, indent=2, ensure_ascii=False)
    
    # 保存文本格式摘要
    summary_text = create_metrics_summary_table(report)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    
    print(f"✓ 指标报告已保存到: {filepath}")
    print(f"✓ 详细数据已保存到: {json_file}")
