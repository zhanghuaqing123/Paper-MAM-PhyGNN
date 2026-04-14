"""
Pure Physics Baseline Model for Ablation Study

This model uses ONLY the physical Laplace operator (no neural networks):
    dT/dt = α∇²T + Q + boundary_terms

Used as a baseline to demonstrate the contribution of neural network components.
"""
import torch
import torch.nn as nn

from src.utils.padding import graph_padding
from src.datasets.data import Graph


class PurePhysicsModel(nn.Module):
    """
    Pure physics-based thermal solver using only discrete Laplace operator.
    No trainable parameters - serves as baseline for ablation studies.
    """
    def __init__(self, dtype, device, integral, phys_mode='thermal'):
        super(PurePhysicsModel, self).__init__()
        self.dtype = dtype
        self.device = device
        self.phys_mode = phys_mode
        
        # Select time integration method
        update_fn = {
            1: self.update_euler,
            2: self.update_rk2,
            4: self.update_rk4
        }
        self.update = update_fn[integral]
        
        print("=" * 60)
        print("🔬 ABLATION MODE: Pure Physics Baseline")
        print("=" * 60)
        print("Using ONLY physical Laplace operator (∇²T)")
        print("No neural network parameters")
        print("Equation: dT/dt = α∇²T + Q + boundary_terms")
        print("=" * 60)

    def _reset_q_step(self, graph):
        if hasattr(graph, 'q_seq'):
            graph.q_step_idx = 0

    def _get_current_q(self, graph):
        q = None
        if hasattr(graph, 'q_seq'):
            try:
                q_step_idx = int(getattr(graph, 'q_step_idx', 0))
                max_idx = max(int(graph.q_seq.shape[1]) - 1, 0)
                q_step_idx = min(max(q_step_idx, 0), max_idx)
                q = graph.q_seq[:, q_step_idx, :]
            except Exception:
                q = None
        if (q is None) and hasattr(graph, 'q'):
            q = getattr(graph, 'q')
        return q

    def _advance_q_step(self, graph):
        if hasattr(graph, 'q_seq'):
            try:
                current = int(getattr(graph, 'q_step_idx', 0))
                max_idx = max(int(graph.q_seq.shape[1]) - 1, 0)
                graph.q_step_idx = min(current + 1, max_idx)
            except Exception:
                pass
    
    def forward(self, graph, steps, reset_q_step=True):
        """
        Roll out temperature field for 'steps' time steps.
        
        Args:
            graph: Graph(y=[bn,d], pos=[bn,2], edge_index, laplace_matrix, etc.)
            steps: number of time steps to predict
        
        Returns:
            loss_states: [t, n', d] temperature predictions at truth nodes
        """
        loss_states = [graph.y]
        
        # q_seq is sampled on physical steps, so all RK stages within one
        # physical update must reuse the same source slice.
        if reset_q_step:
            self._reset_q_step(graph)
        
        # Unroll for first step
        graph_next = self.update(graph)
        loss_states.append(graph_next.y)
        graph = graph_next.detach()
        
        # Unroll for remaining steps
        for step in range(steps - 1):
            graph_next = self.update(graph)
            loss_states.append(graph_next.y)
            graph = graph_next
        
        # Stack and select truth nodes
        loss_states = torch.stack(loss_states, dim=0)  # [t, bn, d]
        return torch.index_select(loss_states, 1, graph.truth_index)
    
    def get_temporal_diff(self, graph):
        """
        Compute dT/dt using pure physics.
        
        Returns:
            dT/dt: [bn, 1] temperature rate of change
        """
        # ========================================
        # 1. Compute Laplace operator: ∇²T = L @ T
        # ========================================
        laplace = self._compute_laplace(graph)  # [bn, 1]
        
        # ========================================
        # 2. Thermal diffusivity: α = κ/(ρ·cp)
        # ========================================
        kappa = getattr(graph, 'kappa')
        rho = getattr(graph, 'rho')
        cp = getattr(graph, 'cp')
        alpha = kappa / (rho * cp + 1e-12)
        
        # Scale by reference value for non-dimensionalization
        alpha_ref = getattr(graph, 'alpha_ref', None)
        if alpha_ref is None:
            scale_alpha = alpha
        else:
            scale_alpha = alpha / (alpha_ref + 1e-12)
        
        # Base equation: dT/dt = α∇²T
        base = scale_alpha * laplace  # [bn, 1]
        
        # ========================================
        # 3. Heat source term: Q (laser/volumetric)
        # ========================================
        q = self._get_current_q(graph)
        
        if q is not None:
            # Non-dimensionalize heat source
            L_ref_val = getattr(graph, 'L_ref', None)
            alpha_ref_val = getattr(graph, 'alpha_ref', None)
            T_ref_val = getattr(graph, 'T_ref', None)
            
            if (L_ref_val is not None) and (alpha_ref_val is not None) and (T_ref_val is not None):
                t_ref_val = (L_ref_val ** 2) / (alpha_ref_val + 1e-12)
                q_star = q * t_ref_val / ((rho * cp + 1e-12) * (T_ref_val + 1e-12))
                base = base + q_star
            else:
                base = base + q
        
        # ========================================
        # 4. Boundary conditions (Robin BC: convection + radiation)
        # ========================================
        h = getattr(graph, 'h', None)
        epsilon = getattr(graph, 'epsilon', None)
        sigma = getattr(graph, 'sigma', None)
        T_inf = getattr(graph, 'T_inf', None)
        T_ref = getattr(graph, 'T_ref', None)
        L_ref = getattr(graph, 'L_ref', None)
        
        robin = None
        
        # Convection: h(T - T_inf)
        if (h is not None) and (kappa is not None):
            L_ref_val = getattr(graph, 'L_ref', torch.ones_like(kappa))
            Bi = h * L_ref_val / (kappa + 1e-12)
            conv = Bi * (graph.y - (T_inf if T_inf is not None else 0.0))
            robin = conv
        
        # Radiation: εσ(T⁴ - T_inf⁴)
        if (epsilon is not None) and (sigma is not None) and (kappa is not None):
            L_ref_val = getattr(graph, 'L_ref', torch.ones_like(kappa))
            if T_ref is not None:
                Rad = epsilon * sigma * (T_ref ** 3) * L_ref_val / (kappa + 1e-12)
            else:
                Rad = epsilon * sigma * L_ref_val / (kappa + 1e-12)
            
            # Clamp temperature to prevent overflow
            T_clamped = torch.clamp(graph.y, min=0.0, max=10.0)
            T_inf_clamped = torch.clamp(T_inf if T_inf is not None else 0.0, min=0.0, max=5.0)
            rad = Rad * (T_clamped ** 4 - T_inf_clamped ** 4)
            robin = rad if robin is None else (robin + rad)
        
        # Apply boundary conditions to ROBIN nodes only
        if robin is not None:
            from src.utils.utils import NodeTypeThermal
            mask_robin = (graph.node_type == NodeTypeThermal.ROBIN)
            if torch.any(mask_robin):
                # Subtract heat loss (negative contribution)
                base = base - robin * mask_robin.float().unsqueeze(-1)
        
        return base
    
    def _compute_laplace(self, graph):
        """
        Compute discrete Laplace operator: ∇²T = L @ T
        
        Uses precomputed Laplace matrix from dataset (Voronoi-based discretization).
        Optimized to avoid huge block_diag matrix.
        
        Args:
            graph: contains laplace_matrix, batch, y
        
        Returns:
            laplace: [bn, 1] discrete Laplacian of temperature field
        """
        # Handle both list and stacked tensor formats
        if isinstance(graph.laplace_matrix, list):
            laplace_matrices = graph.laplace_matrix
        else:
            laplace_matrices = list(graph.laplace_matrix.unbind(dim=0))
        
        batch_size = len(laplace_matrices)
        batch_ids = graph.batch  # [total_nodes]
        
        # Compute Laplace for each graph separately
        laplace_list = []
        for i in range(batch_size):
            mask = (batch_ids == i)
            y_i = graph.y[mask]  # [n_nodes_i, 1]
            laplace_i = laplace_matrices[i] @ y_i  # [n_nodes_i, 1]
            laplace_list.append(laplace_i)
        
        return torch.cat(laplace_list, dim=0)  # [total_nodes, 1]
    
    def update_euler(self, graph):
        """Euler time integration: y_new = y_old + dt * dT/dt"""
        graph = graph.clone()
        dT_dt = self.get_temporal_diff(graph)
        graph.y = graph.y + dT_dt * graph.dt
        self._advance_q_step(graph)
        # Clamp temperature to physical bounds
        graph.y = torch.clamp(graph.y, min=0.0)
        graph_padding(graph)
        return graph
    
    def update_rk2(self, graph):
        """
        RK2 (Runge-Kutta 2nd order) time integration.
        More accurate than Euler for thermal diffusion.
        """
        graph = graph.clone()
        U0 = graph.y.clone()
        
        # Stage 1: K1 = f(t, y)
        K1 = self.get_temporal_diff(graph)
        U1 = U0 + K1 * graph.dt
        graph.y = U1
        graph_padding(graph)
        
        # Stage 2: K2 = f(t+dt, y+K1*dt)
        K2 = self.get_temporal_diff(graph)
        
        # Final update: y_new = y_old + dt * (K1 + K2) / 2
        graph.y = U0 + K1 * graph.dt / 2 + K2 * graph.dt / 2
        self._advance_q_step(graph)
        
        # Clamp temperature to physical bounds
        graph.y = torch.clamp(graph.y, min=0.0)
        graph_padding(graph)
        return graph
    
    def update_rk4(self, graph):
        """RK4 (Runge-Kutta 4th order) time integration."""
        graph = graph.clone()
        U0 = graph.y.clone()
        dt = graph.dt
        
        # Stage 1
        K1 = self.get_temporal_diff(graph)
        graph.y = U0 + K1 * dt / 2
        graph_padding(graph)
        
        # Stage 2
        K2 = self.get_temporal_diff(graph)
        graph.y = U0 + K2 * dt / 2
        graph_padding(graph)
        
        # Stage 3
        K3 = self.get_temporal_diff(graph)
        graph.y = U0 + K3 * dt
        graph_padding(graph)
        
        # Stage 4
        K4 = self.get_temporal_diff(graph)
        
        # Final update: RK4 weighted average
        graph.y = U0 + (K1 + 2*K2 + 2*K3 + K4) * dt / 6
        self._advance_q_step(graph)
        
        # Clamp temperature to physical bounds
        graph.y = torch.clamp(graph.y, min=0.0)
        graph_padding(graph)
        return graph
    
    def count_parameters(self):
        """Return (total, mpnn, laplace) parameter counts."""
        return 0, 0, 0  # Pure physics model has no trainable parameters
