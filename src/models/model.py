import torch
import torch.nn as nn

from .mpnn_block import MPNNBlock
from .encoder_decoder import Encoder, Decoder
from src.utils.padding import graph_padding
from src.datasets.data import Graph
from src.models.laplace_block import LaplaceBlock


class Model(nn.Module):
    def __init__(self, encoder_config, mpnn_block_config, decoder_config,
                 laplace_block_config, dtype, device, integral, phys_mode='flow',
                 use_laplace: bool = True, laplace_weight: float = 1.0):
        super(Model, self).__init__()
        self.dtype = dtype
        self.device = device
        self.phys_mode = phys_mode  # 'flow' or 'thermal'
        # --- 调试开关（一次性打印保护） ---
        self.debug_stats = False  # 基础汇总调试，最多打印一次
        self.debug_detail = False  # 详细分项调试，最多打印一次
        self._stats_printed = False
        self._y_logged = False  # graph.y 相关日志仅打印一次
        self._detail_logged = False  # 详细分项日志仅打印一次

        self.node_encoder = Encoder(encoder_config['node_encoder_layers'])
        self.edge_encoder = Encoder(encoder_config['edge_encoder_layers'])
        self.mpnn_block = MPNNBlock(
            mpnn_layers=mpnn_block_config['mpnn_layers'],
            mpnn_num=mpnn_block_config['mpnn_num']
        )
        self.decoder = Decoder(decoder_config['node_decoder_layers'])
        self.laplace_block = LaplaceBlock(
            enc_dim=laplace_block_config['in_dim'],
            h_dim=laplace_block_config['h_dim'],
            out_dim=laplace_block_config['out_dim']
        )
        # Laplace toggle & weighting
        self.use_laplace = bool(use_laplace)
        self.laplace_weight = float(laplace_weight)

        update_fn = {
            1: self.update_euler,
            2: self.update_rk2,
            4: self.update_rk4
        }
        self.update = update_fn[integral]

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

        Args:
            graph (Graph): Graph(y=(bn, d), pos=(bn, 2), edge_index=(2, be),
                laplace_matrix=(b, n, n))
            steps (int): steps of roll-out
        Returns:

        """
        loss_states = [graph.y] # [bn, 2]
        # q_seq is sampled on physical steps, so all RK stages within one
        # physical update must reuse the same source slice.
        if reset_q_step:
            self._reset_q_step(graph)
        # unroll for 1 step
        graph_next = self.update(graph)
        loss_states.append(graph_next.y)

        graph = graph_next.detach()
        # graph = graph_next
        # unroll for steps-1
        for step in range(steps - 1):
            graph_next = self.update(graph)
            loss_states.append(graph_next.y)
            graph = graph_next

        # [t, bn, 2]
        loss_states = torch.stack(loss_states, dim=0)
        return torch.index_select(loss_states, 1, graph.truth_index)

    def get_temporal_diff(self, graph):
        """

        Args:
            graph (Graph): Graph(y=(bn, d), pos=(bn, 2), edge_index=(2, be),
                laplace_matrix=(b, n, n))

        Returns:

        """
        # (bn, d+2) -> (bn, h)
        graph.state_node = self.node_encoder(
            torch.cat((graph.y, graph.pos), dim=-1))
        # store dirichlet value
        if hasattr(graph, 'dirichlet_index'):
            graph.dirichlet_h_value = torch.index_select(
                graph.state_node, 0, graph.dirichlet_index)
            graph.inlet_h_value = torch.index_select(
                graph.state_node, 0, graph.inlet_index)

        rel_state = graph.y[graph.edge_index[1, :]] - \
                    graph.y[graph.edge_index[0, :]]  # (be, 2)
        # (be, 5) -> (be, h)
        graph.state_edge = self.edge_encoder(
            torch.cat((rel_state, graph.edge_attr), dim=-1))
        mpnn_out = self.mpnn_block(graph)  # (bn, h)
        decoder_out = self.decoder(mpnn_out)  # (bn, d)

        # laplace (always compute to keep DDP happy; weight can be 0 when disabled)
        laplace_out = self.laplace_block(graph)  # (bn, d)
        weight = self.laplace_weight if self.use_laplace else 0.0  # 可调/可关的 Laplace 校正
        laplace = laplace_out * weight

        # gt_e5_index = laplace > 1.0e+3
        # gt_e5 = torch.sum(gt_e5_index, dim=0)
        # le_e5_index = laplace < -1.0e+4
        # le_e5 = torch.sum(le_e5_index, dim=0)
        # gt_pos_u = graph.pos[gt_e5_index[:, 0]]
        # flag_u = on_boundary(gt_pos_u)
        # flag_u_true = torch.sum(flag_u)
        # gt_pos_v = graph.pos[gt_e5_index[:, 1]]
        # flag_v = on_boundary(gt_pos_v)
        # flag_v_true = torch.sum(flag_v)
        #
        # plot_meshcolor(
        #     U=laplace.detach().cpu().numpy(),
        #     pos=graph.pos.detach().cpu().numpy(),
        #     tri=graph.face.permute(1, 0).detach().cpu().numpy()
        # )
        # fig, ax = plt.subplots(2, 1)
        # ax[0].scatter(graph.pos[gt_e5_index[:, 0], 0].detach().cpu().numpy(),
        #               graph.pos[gt_e5_index[:, 0], 1].detach().cpu().numpy())
        # ax[0].set_title('u laplace gt e+3')
        # ax[1].scatter(graph.pos[gt_e5_index[:, 1], 0].detach().cpu().numpy(),
        #               graph.pos[gt_e5_index[:, 1], 1].detach().cpu().numpy())
        # ax[1].set_title('v laplace gt e+3')
        # ax[0].set_xlim(0, 16)
        # ax[0].set_ylim(0, 8)
        # ax[0].set_aspect('equal')
        # ax[1].set_xlim(0, 16)
        # ax[1].set_ylim(0, 8)
        # ax[1].set_aspect('equal')
        # plt.show()

        if self.phys_mode == 'flow':
            # (bn, 1) * (bn, 2) + (bn, 2) -> (bn, 2)
            u_m, rho, D, mu = graph.u_m, graph.rho, graph.r * 2, graph.mu  # (bn, 1)
            Re = rho * D * u_m / mu  # (bn, 1)
            out = 1 / Re * laplace + decoder_out
            return out
        else:  # thermal
            # alpha term
            kappa = getattr(graph, 'kappa')
            rho = getattr(graph, 'rho')
            cp = getattr(graph, 'cp')
            alpha = kappa / (rho * cp + 1e-12)  # Increased epsilon for better numerical stability
            alpha_ref = getattr(graph, 'alpha_ref', None)
            if alpha_ref is None:
                # fallback to 1.0 keeps previous behavior
                scale_alpha = alpha
            else:
                scale_alpha = alpha / (alpha_ref + 1e-12)  # Increased epsilon
            base = scale_alpha * laplace + decoder_out  # (bn,1)

            # Add moving heat source term (Scheme A):
            # If dataset provides per-window current-step q (dimensional),
            # convert to non-dimensional Q* = Q_dim * t_ref / (rho*cp*T_ref) when refs exist.
            # If refs are missing, add q directly assuming it is already scaled.
            # Prefer per-step q from q_seq if available, else fallback to q.
            # q_seq is indexed by physical step, not RK stage.
            q = self._get_current_q(graph)
            if q is not None:
                # Prefer using provided references for consistent scaling
                L_ref_val = getattr(graph, 'L_ref', None)
                alpha_ref_val = getattr(graph, 'alpha_ref', None)
                T_ref_val = getattr(graph, 'T_ref', None)
                if (L_ref_val is not None) and (alpha_ref_val is not None) and (T_ref_val is not None):
                    t_ref_val = (L_ref_val ** 2) / (alpha_ref_val + 1e-12)
                    q_star = q * t_ref_val / ((rho * cp + 1e-12) * (T_ref_val + 1e-12))
                    base = base + q_star
                else:
                    # Assume q is already non-dimensional
                    base = base + q

            # Robin (nondimensional form): Bi*(T*-T_inf*) + Rad*(T*^4 - T_inf*^4)
            # Here, if normalize=True in dataset, T, T_inf are already scaled by T_ref.
            # Compute Bi, Rad per-node
            h = getattr(graph, 'h', None)
            epsilon = getattr(graph, 'epsilon', None)
            sigma = getattr(graph, 'sigma', None)
            T_inf = getattr(graph, 'T_inf', None)
            T_ref = getattr(graph, 'T_ref', None)  # optional
            L_ref = getattr(graph, 'L_ref', None)  # used for non-dimensionalization, not in Bi/Rad calculation

            robin = None
            if (h is not None) and (kappa is not None):
                # Correct Biot number: Bi = hL_ref/κ
                # In nondimensional form, L_ref is implicitly 1.0 in coordinates, but we need it for heat transfer
                L_ref_val = getattr(graph, 'L_ref', torch.ones_like(kappa))
                Bi = h * L_ref_val / (kappa + 1e-12)
                conv = Bi * (graph.y - (T_inf if T_inf is not None else 0.0))
                robin = conv
            if (epsilon is not None) and (sigma is not None) and (kappa is not None):
                L_ref_val = getattr(graph, 'L_ref', torch.ones_like(kappa))
                if T_ref is not None:
                    # Correct radiation number: Rad = εσT_ref³L_ref/κ
                    Rad = epsilon * sigma * (T_ref ** 3) * L_ref_val / (kappa + 1e-12)
                else:
                    # no T_ref; use dimensional form (not recommended for non-dimensionalized system)
                    Rad = epsilon * sigma * L_ref_val / (kappa + 1e-12)
                # 辐射项数值保护：限制 T/T_inf，避免 T^4 溢出
                T_clamped = torch.clamp(graph.y, min=-100.0, max=100.0)
                T_inf_clamped = torch.clamp(T_inf if T_inf is not None else 0.0, min=-100.0, max=100.0)
                rad = Rad * (T_clamped ** 4 - T_inf_clamped ** 4)
                robin = rad if robin is None else (robin + rad)

            if robin is not None:
                # More robust ROBIN node identification
                from src.utils.utils import NodeTypeThermal
                mask_robin = (graph.node_type == NodeTypeThermal.ROBIN)
                mask_robin = mask_robin.view(-1, 1).to(base.dtype)
                base = base - robin * mask_robin

            # Detailed debug statistics for component-wise analysis
            if (getattr(self, 'debug_detail', False) or getattr(graph, 'debug_detail', False)) and (not self._detail_logged):
                try:
                    # Laplace contribution
                    laplace_contrib = scale_alpha * laplace
                    lap_contrib_min = laplace_contrib.detach().min().item()
                    lap_contrib_mean = laplace_contrib.detach().mean().item()
                    lap_contrib_max = laplace_contrib.detach().max().item()
                    lap_contrib_l2 = laplace_contrib.detach().norm().item()
                    
                    # Decoder contribution
                    dec_min = decoder_out.detach().min().item()
                    dec_mean = decoder_out.detach().mean().item()
                    dec_max = decoder_out.detach().max().item()
                    dec_l2 = decoder_out.detach().norm().item()
                    
                    # Base after laplace + decoder
                    base_after_ld = scale_alpha * laplace + decoder_out
                    base_ld_min = base_after_ld.detach().min().item()
                    base_ld_mean = base_after_ld.detach().mean().item()
                    base_ld_max = base_after_ld.detach().max().item()
                    
                    # Heat source contribution
                    q_contrib_min = q_contrib_mean = q_contrib_max = q_contrib_l2 = 0.0
                    if q is not None:
                        if 'q_star' in locals():
                            q_contrib_min = q_star.detach().min().item()
                            q_contrib_mean = q_star.detach().mean().item()
                            q_contrib_max = q_star.detach().max().item()
                            q_contrib_l2 = q_star.detach().norm().item()
                        else:
                            q_contrib_min = q.detach().min().item()
                            q_contrib_mean = q.detach().mean().item()
                            q_contrib_max = q.detach().max().item()
                            q_contrib_l2 = q.detach().norm().item()
                    
                    # Robin boundary condition contribution
                    robin_contrib_min = robin_contrib_mean = robin_contrib_max = robin_contrib_l2 = 0.0
                    robin_node_count = 0
                    if robin is not None:
                        from src.utils.utils import NodeTypeThermal
                        mask_robin_debug = (graph.node_type == NodeTypeThermal.ROBIN)
                        robin_node_count = mask_robin_debug.sum().item()
                        robin_actual = robin * mask_robin_debug.view(-1, 1).to(robin.dtype)
                        robin_contrib_min = robin_actual.detach().min().item()
                        robin_contrib_mean = robin_actual.detach().mean().item()
                        robin_contrib_max = robin_actual.detach().max().item()
                        robin_contrib_l2 = robin_actual.detach().norm().item()
                        
                        # Separate conv and rad contributions if available
                        if 'conv' in locals():
                            conv_actual = conv * mask_robin_debug.view(-1, 1).to(conv.dtype)
                            conv_min = conv_actual.detach().min().item()
                            conv_max = conv_actual.detach().max().item()
                        else:
                            conv_min = conv_max = 0.0
                        if 'rad' in locals():
                            rad_actual = rad * mask_robin_debug.view(-1, 1).to(rad.dtype)
                            rad_min = rad_actual.detach().min().item()
                            rad_max = rad_actual.detach().max().item()
                        else:
                            rad_min = rad_max = 0.0
                    
                    # Final base value
                    base_final_min = base.detach().min().item()
                    base_final_mean = base.detach().mean().item()
                    base_final_max = base.detach().max().item()
                    base_final_l2 = base.detach().norm().item()
                    
                    # Print detailed information
                    print("\n" + "="*80)
                    print("[DEBUG-DETAIL] Component-wise analysis of get_temporal_diff")
                    print("="*80)
                    print(f"[DEBUG-DETAIL] 1. Laplace contribution (scale_alpha * laplace):")
                    print(f"    min/mean/max/L2 = {lap_contrib_min:.4e} / {lap_contrib_mean:.4e} / {lap_contrib_max:.4e} / {lap_contrib_l2:.4e}")
                    print(f"    scale_alpha = {scale_alpha.detach().mean().item():.4e}")
                    print(f"    laplace raw max = {laplace.detach().abs().max().item():.4e}")
                    
                    print(f"[DEBUG-DETAIL] 2. Decoder contribution:")
                    print(f"    min/mean/max/L2 = {dec_min:.4e} / {dec_mean:.4e} / {dec_max:.4e} / {dec_l2:.4e}")
                    
                    print(f"[DEBUG-DETAIL] 3. Base after laplace + decoder:")
                    print(f"    min/mean/max = {base_ld_min:.4e} / {base_ld_mean:.4e} / {base_ld_max:.4e}")
                    
                    if q is not None:
                        print(f"[DEBUG-DETAIL] 4. Heat source contribution:")
                        print(f"    min/mean/max/L2 = {q_contrib_min:.4e} / {q_contrib_mean:.4e} / {q_contrib_max:.4e} / {q_contrib_l2:.4e}")
                        if 'q_star' in locals():
                            print(f"    q_star used (normalized)")
                        else:
                            print(f"    q used (assumed already normalized)")
                    
                    if robin is not None:
                        print(f"[DEBUG-DETAIL] 5. Robin boundary condition contribution:")
                        print(f"    ROBIN node count = {robin_node_count}")
                        print(f"    Total robin contribution min/mean/max/L2 = {robin_contrib_min:.4e} / {robin_contrib_mean:.4e} / {robin_contrib_max:.4e} / {robin_contrib_l2:.4e}")
                        if 'conv' in locals():
                            print(f"    Conv component min/max = {conv_min:.4e} / {conv_max:.4e}")
                        if 'rad' in locals():
                            print(f"    Rad component min/max = {rad_min:.4e} / {rad_max:.4e}")
                            if 'Rad' in locals():
                                print(f"    Rad coefficient = {Rad.detach().mean().item():.4e}")
                    
                    print(f"[DEBUG-DETAIL] 6. Final base value (return value):")
                    print(f"    min/mean/max/L2 = {base_final_min:.4e} / {base_final_mean:.4e} / {base_final_max:.4e} / {base_final_l2:.4e}")
                    print("="*80 + "\n")
                except Exception as e:
                    print(f"[DEBUG-DETAIL] Error in detailed debug: {e}")
                    import traceback
                    traceback.print_exc()
                self._detail_logged = True

            # Debug statistics (printed once unless reset) — 分项/汇总调试输出
            if (getattr(self, 'debug_stats', False) or getattr(graph, 'debug_stats', False)) and (not self._stats_printed):
                try:
                    lap_max = laplace.detach().abs().max().item()
                    dec_max = decoder_out.detach().abs().max().item()
                    dt_min = graph.dt.detach().min().item()
                    dt_mean = graph.dt.detach().mean().item()
                    print("graph.dt:", graph.dt)
                    dt_max = graph.dt.detach().max().item()
                    y_min = graph.y.detach().min().item()
                    y_mean = graph.y.detach().mean().item()
                    y_max = graph.y.detach().max().item()
                    y4_max = (graph.y.detach() ** 4).max().item()

                    # coefficients if available - safely check if variables exist in current scope
                    conv_coeff_min = conv_coeff_max = None
                    rad_coeff_min = rad_coeff_max = None
                    try:
                        if (h is not None) and (kappa is not None):
                            L_ref_val = getattr(graph, 'L_ref', torch.ones_like(kappa))
                            Bi_debug = h * L_ref_val / (kappa + 1e-12)
                            conv_coeff_min = Bi_debug.detach().min().item()
                            conv_coeff_max = Bi_debug.detach().max().item()
                        if (epsilon is not None) and (sigma is not None) and (kappa is not None):
                            L_ref_val = getattr(graph, 'L_ref', torch.ones_like(kappa))
                            if T_ref is not None:
                                Rad_debug = epsilon * sigma * (T_ref ** 3) * L_ref_val / (kappa + 1e-12)
                            else:
                                Rad_debug = epsilon * sigma * L_ref_val / (kappa + 1e-12)
                            rad_coeff_min = Rad_debug.detach().min().item()
                            rad_coeff_max = Rad_debug.detach().max().item()
                    except Exception:
                        pass

                    msg = [
                        f"[DEBUG] laplace|max|={lap_max:.4e}",
                        f"decoder_out|max|={dec_max:.4e}",
                        f"dt* min/mean/max= {dt_min:.4e} / {dt_mean:.4e} / {dt_max:.4e}",
                        f"T* min/mean/max= {y_min:.4e} / {y_mean:.4e} / {y_max:.4e}",
                        f"(T*^4) max= {y4_max:.4e}",
                    ]
                    if conv_coeff_min is not None:
                        msg.append(f"conv_coeff (h L_ref^2 / kappa) min/max= {conv_coeff_min:.4e} / {conv_coeff_max:.4e}")
                    if rad_coeff_min is not None:
                        msg.append(f"rad_coeff (eps sigma T_ref^3 L_ref^2 / kappa) min/max= {rad_coeff_min:.4e} / {rad_coeff_max:.4e}")
                    print(" | ".join(msg))
                except Exception:
                    pass
                self._stats_printed = True

            # Final numerical stability check - clamp output to prevent extreme values
            # base = torch.clamp(base, min=-1000.0, max=1000.0)
            return base


    def update_euler(self, graph):
        out = self.get_temporal_diff(graph)
        y_prev = graph.y
        graph.y = graph.y + out * graph.dt
        self._advance_q_step(graph)
        # padding
        graph_padding(graph)

        # Optional one-shot print of y/out 更新前后量级，受 debug_stats 控制
        if (getattr(self, 'debug_stats', False) or getattr(graph, 'debug_stats', False)) and (not self._y_logged):
            try:
                y0_min = y_prev.detach().min().item();   y0_mean = y_prev.detach().mean().item();   y0_max = y_prev.detach().max().item()
                out_min = out.detach().min().item();      out_mean = out.detach().mean().item();      out_max = out.detach().max().item()
                y1_min = graph.y.detach().min().item();   y1_mean = graph.y.detach().mean().item();   y1_max = graph.y.detach().max().item()
                dt_min = graph.dt.detach().min().item();  dt_mean = graph.dt.detach().mean().item();  dt_max = graph.dt.detach().max().item()
                y0_l2 = y_prev.detach().norm().item();    out_l2 = out.detach().norm().item();        y1_l2 = graph.y.detach().norm().item()
                print(f"[Y-DEBUG] y0 min/mean/max= {y0_min:.4e}/{y0_mean:.4e}/{y0_max:.4e} | ||y0||2={y0_l2:.4e}")
                print(f"[Y-DEBUG] out min/mean/max= {out_min:.4e}/{out_mean:.4e}/{out_max:.4e} | ||out||2={out_l2:.4e}")
                print(f"[Y-DEBUG] dt*  min/mean/max= {dt_min:.4e}/{dt_mean:.4e}/{dt_max:.4e}")
                print(f"[Y-DEBUG] y1 min/mean/max= {y1_min:.4e}/{y1_mean:.4e}/{y1_max:.4e} | ||y1||2={y1_l2:.4e}")
            except Exception:
                pass
            self._y_logged = True

        return graph

    def update_rk2(self, graph):

        U0 = graph.y
        K1 = self.get_temporal_diff(graph)  # (bn, d) where d=2 for flow, d=1 for thermal
        U1 = U0 + K1 * graph.dt  # (bn, d) + (bn, d) * (bn, 1) -> (bn, d)
        
        # 不在这里clamp! 保持RK2的数学正确性
        # K2需要基于真实的U1计算，而不是clamp后的值
        
        # Checkpoint 1: After K1 calculation
        if (getattr(self, 'debug_detail', False) or getattr(graph, 'debug_detail', False)) and (not getattr(self, '_y_logged', False)):
            try:
                u0_min = U0.detach().min().item()
                u0_mean = U0.detach().mean().item()
                u0_max = U0.detach().max().item()
                k1_min = K1.detach().min().item()
                k1_mean = K1.detach().mean().item()
                k1_max = K1.detach().max().item()
                k1_l2 = K1.detach().norm().item()
                dt_val = graph.dt.detach().mean().item()
                u1_min = U1.detach().min().item()
                u1_mean = U1.detach().mean().item()
                u1_max = U1.detach().max().item()
                print("\n" + "="*80)
                print("[RK2-CHECK1] After K1 calculation and U1 = U0 + K1*dt")
                print("="*80)
                print(f"[RK2-CHECK1] U0 (initial state) min/mean/max = {u0_min:.4e} / {u0_mean:.4e} / {u0_max:.4e}")
                print(f"[RK2-CHECK1] K1 (first derivative) min/mean/max/L2 = {k1_min:.4e} / {k1_mean:.4e} / {k1_max:.4e} / {k1_l2:.4e}")
                print(f"[RK2-CHECK1] dt* = {dt_val:.4e}")
                print(f"[RK2-CHECK1] U1 = U0 + K1*dt min/mean/max = {u1_min:.4e} / {u1_mean:.4e} / {u1_max:.4e}")
                if u1_max > 2.0 or u1_min < -0.5:
                    print(f"[RK2-WARNING] U1超出合理范围[0,1]！这可能导致K2计算时使用异常温度值")
                print("="*80 + "\n")
            except Exception as e:
                print(f"[RK2-CHECK1] Error: {e}")
        
        graph.y = U1
        # padding
        graph_padding(graph)

        K2 = self.get_temporal_diff(graph)
        
        # Checkpoint 2: After K2 calculation
        if (getattr(self, 'debug_detail', False) or getattr(graph, 'debug_detail', False)) and (not getattr(self, '_y_logged', False)):
            try:
                k2_min = K2.detach().min().item()
                k2_mean = K2.detach().mean().item()
                k2_max = K2.detach().max().item()
                k2_l2 = K2.detach().norm().item()
                out_eff = (K1 + K2) / 2
                out_eff_min = out_eff.detach().min().item()
                out_eff_mean = out_eff.detach().mean().item()
                out_eff_max = out_eff.detach().max().item()
                out_eff_l2 = out_eff.detach().norm().item()
                print("\n" + "="*80)
                print("[RK2-CHECK2] After K2 calculation")
                print("="*80)
                print(f"[RK2-CHECK2] K2 (second derivative) min/mean/max/L2 = {k2_min:.4e} / {k2_mean:.4e} / {k2_max:.4e} / {k2_l2:.4e}")
                print(f"[RK2-CHECK2] out_eff = (K1+K2)/2 min/mean/max/L2 = {out_eff_min:.4e} / {out_eff_mean:.4e} / {out_eff_max:.4e} / {out_eff_l2:.4e}")
                print("="*80 + "\n")
            except Exception as e:
                print(f"[RK2-CHECK2] Error: {e}")
        
        graph.y = U0 + K1 * graph.dt / 2 + K2 * graph.dt / 2
        self._advance_q_step(graph)
        
        # NOTE: 终态不再 clamp，保留原始数值以便调试/分析
        
        # Checkpoint 3: Final y1
        if (getattr(self, 'debug_detail', False) or getattr(graph, 'debug_detail', False)) and (not getattr(self, '_y_logged', False)):
            try:
                y1_min = graph.y.detach().min().item()
                y1_mean = graph.y.detach().mean().item()
                y1_max = graph.y.detach().max().item()
                y1_l2 = graph.y.detach().norm().item()
                print("\n" + "="*80)
                print("[RK2-CHECK3] Final y1 = U0 + (K1+K2)*dt/2")
                print("="*80)
                print(f"[RK2-CHECK3] y1 (final state) min/mean/max/L2 = {y1_min:.4e} / {y1_mean:.4e} / {y1_max:.4e} / {y1_l2:.4e}")
                if y1_max > 1.5 or y1_min < -0.2:
                    print(f"[RK2-WARNING] y1超出归一化范围[0,1]！最大值{y1_max:.4e}，最小值{y1_min:.4e}")
                    print(f"[RK2-WARNING] 这会导致数值不稳定和梯度爆炸")
                print("="*80 + "\n")
            except Exception as e:
                print(f"[RK2-CHECK3] Error: {e}")
        
        # padding
        graph_padding(graph)

        # Optional one-shot print (RK2): y0/y1 与等效导数 out_eff=(K1+K2)/2 的量级
        if (getattr(self, 'debug_stats', False) or getattr(graph, 'debug_stats', False)) and (not getattr(self, '_y_logged', False)):
            try:
                y0_min = U0.detach().min().item();    y0_mean = U0.detach().mean().item();    y0_max = U0.detach().max().item()
                out_eff = (K1 + K2) / 2
                out_min = out_eff.detach().min().item(); out_mean = out_eff.detach().mean().item(); out_max = out_eff.detach().max().item()
                y1_min = graph.y.detach().min().item(); y1_mean = graph.y.detach().mean().item(); y1_max = graph.y.detach().max().item()
                dt_min = graph.dt.detach().min().item(); dt_mean = graph.dt.detach().mean().item(); dt_max = graph.dt.detach().max().item()
                y0_l2 = U0.detach().norm().item();     out_l2 = out_eff.detach().norm().item();   y1_l2 = graph.y.detach().norm().item()
                print(f"[Y-DEBUG-RK2] y0 min/mean/max= {y0_min:.4e}/{y0_mean:.4e}/{y0_max:.4e} | ||y0||2={y0_l2:.4e}")
                print(f"[Y-DEBUG-RK2] out_eff min/mean/max= {out_min:.4e}/{out_mean:.4e}/{out_max:.4e} | ||out_eff||2={out_l2:.4e}")
                print(f"[Y-DEBUG-RK2] dt*  min/mean/max= {dt_min:.4e}/{dt_mean:.4e}/{dt_max:.4e}")
                print(f"[Y-DEBUG-RK2] y1 min/mean/max= {y1_min:.4e}/{y1_mean:.4e}/{y1_max:.4e} | ||y1||2={y1_l2:.4e}")
            except Exception:
                pass
            self._y_logged = True

        return graph

    def update_rk4(self, graph):
        # stage 1
        U0 = graph.y
        K1 = self.get_temporal_diff(graph)

        # stage 2
        U1 = U0 + K1 * graph.dt / 2.
        graph.y = U1
        # padding
        graph_padding(graph)
        K2 = self.get_temporal_diff(graph)

        # stage 3
        U2 = U0 + K2 * graph.dt / 2.
        graph.y = U2
        # padding
        graph_padding(graph)
        K3 = self.get_temporal_diff(graph)

        # stage 4
        U3 = U0 + K3 * graph.dt
        graph.y = U3
        # padding
        graph_padding(graph)
        K4 = self.get_temporal_diff(graph)

        U4 = U0 + (K1 + 2 * K2 + 2 * K3 + K4) * graph.dt / 6.
        graph.y = U4
        self._advance_q_step(graph)
        # padding
        graph_padding(graph)

        return graph

    def count_parameters(self):
        total = sum([param.nelement() for param in self.parameters()])
        mpnn = self.mpnn_block.count_parameters()
        laplace = self.laplace_block.count_parameters()
        # laplace = 0
        return total, mpnn, laplace


class MyLoss(nn.Module):
    def __init__(self):
        super(MyLoss, self).__init__()
        self.loss_func = nn.MSELoss()

    def forward(self, U_pred, truth, mask=None):
        """
        :param U_pred: [t, n, d] where d=2 for flow, d=1 for thermal
        :param truth: [t, n, d] where d=2 for flow, d=1 for thermal
        :return:
        """
        pred1 = U_pred[1]  # [bxn, 2]
        predn = U_pred[-1]
        new_pred = torch.stack((pred1, predn), dim=0)

        truth1 = truth[1]
        truthn = truth[-1]
        new_truth = torch.stack((truth1, truthn), dim=0)

        if mask is None:
            return self.loss_func(new_pred, new_truth)
        else:
            return self.loss_func(new_pred[:, mask], new_truth[:, mask])


class AllMSELoss(nn.Module):
    def __init__(self):
        super(AllMSELoss, self).__init__()
        self.loss_func = nn.MSELoss()

    def forward(self, U_pred, truth, mask=None):
        if mask is None:
            return self.loss_func(U_pred, truth)
        else:
            return self.loss_func(U_pred[:, mask], truth[:, mask])
