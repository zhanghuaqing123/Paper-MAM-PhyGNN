import os
import os.path as osp
import torch
from torch_geometric.data import InMemoryDataset
import torch_geometric.transforms as T
import h5py
import warnings
import numpy as np
from typing import Union, List, Tuple, Optional

from .data import Graph
from .transform import Periodic, Dirichlet, Neumann, \
    MyDistance, MyCartesian, DirichletInlet, MaskFace, NodeTypeInfo, NodeTypeInfoThermal
from src.utils.utils import add_noise
from src.utils.padding import graph_padding
from src.models.voronoi_laplace import compute_discrete_laplace


class PDEGraphDataset(InMemoryDataset):
    def __init__(self, root, raw_files, processed_file, dataset_start,
                 dataset_used, time_start, time_used, window_size, dtype,
                 training=False, kappa: float = None, rho: float = None, cp: float = None,
                 # optional thermal boundary params for Robin BC approximation
                 h: float = None, epsilon: float = None, T_inf: float = None, sigma: float = 5.67e-8,
                 mode: Optional[str] = None, normalize: bool = False,
                 l_ref: Optional[float] = None, alpha_ref: Optional[float] = None,
                 t_ref: Optional[float] = None, T_ref: Optional[float] = None,
                 dt_value: Optional[float] = None, time_stride: int = 1,
                 material_liquidus_K: Optional[float] = None,
                 rollout_mode: bool = False):
        self.raw_files = raw_files
        self.processed_file = processed_file
        # Make laplace and d_vector files depend on processed_file to avoid conflicts
        self.laplace_file = f'{processed_file}_laplace.pt'
        self.d_file = f'{processed_file}_d_vector.pt'
        self.root = root
        self.training = training
        # Optional physical properties for thermal mode. If provided, will override HDF5 attrs
        self.kappa_value = kappa
        self.rho_value = rho
        self.cp_value = cp
        # Robin boundary parameters (optional)
        self.h_value = h
        self.epsilon_value = epsilon
        self.T_inf_value = T_inf
        self.sigma_value = sigma
        # Optional dt override (physical time step in seconds)
        self.dt_value = dt_value

        self.dataset_start = dataset_start
        self.dataset_used = dataset_used
        self.time_start = time_start
        self.time_used = time_used
        self.window_size = window_size
        self.time_stride = time_stride  # 间隔采样步长
        self.rollout_mode = rollout_mode  # 长时间rollout模式：True=连续不重叠窗口，False=重叠采样窗口（训练模式）
        self.dtype = dtype

        # Normalization config (thermal-only)
        self.normalize = normalize
        self.l_ref = l_ref
        self.alpha_ref = alpha_ref
        self.t_ref = t_ref
        self.T_ref = T_ref
        # Material melting point for temperature clamping (thermal-only)
        self.material_liquidus_K = material_liquidus_K

        # Detect data mode (flow vs thermal) to configure transforms and parsing
        self.mode = 'flow'
        if mode in ('flow', 'thermal'):
            self.mode = mode
        else:
            try:
                with h5py.File(osp.join(root, raw_files), 'r') as f:
                    if '0' in f and 'pos' in f and isinstance(f['0'], h5py.Group):
                        if 'T' in f['0']:
                            self.mode = 'thermal'
            except Exception:
                pass
        warnings.warn(f"PDEGraphDataset mode = {self.mode}, normalize = {self.normalize}")

        # Configure transforms per mode
        self.periodic_trans = None
        if self.mode == 'flow':
            self.dirichlet_trans = Dirichlet()
            self.inlet_trans = DirichletInlet()
            self.neumann_trans = None
            self.node_type_trans = NodeTypeInfo()
            self.mask_face_trans = MaskFace()
            graph_transforms = [
                T.Delaunay(),
                self.mask_face_trans,
                T.FaceToEdge(remove_faces=False),
                MyDistance(norm=True),
                MyCartesian(norm=True),
            ]
            transform = []
            transform.append(self.dirichlet_trans)
            transform.append(self.inlet_trans)
            if self.periodic_trans is not None:
                transform.append(self.periodic_trans)
            if self.neumann_trans is not None:
                transform.append(self.neumann_trans)
            transform.append(self.node_type_trans)
            transform.append(T.Compose(graph_transforms))
        else:  # thermal: no inlet/cylinder specific transforms
            self.dirichlet_trans = None
            self.inlet_trans = None
            self.neumann_trans = None
            self.node_type_trans = NodeTypeInfoThermal()
            self.mask_face_trans = None
            graph_transforms = [
                T.Delaunay(),
                T.FaceToEdge(remove_faces=False),
                MyDistance(norm=True),
                MyCartesian(norm=True),
            ]
            transform = [self.node_type_trans, T.Compose(graph_transforms)]


        super(PDEGraphDataset, self).__init__(
            root=root,
            transform=None,
            pre_transform=T.Compose(transform),
            pre_filter=None
        )
        # Robust load: if processed file is corrupted/incomplete, re-process
        try:
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        except Exception:
            try:
                import os
                if os.path.exists(self.processed_paths[0]):
                    os.remove(self.processed_paths[0])
            except Exception:
                pass
            # Rebuild processed data
            self.process()
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self) -> Union[str, List[str], Tuple]:
        return self.raw_files

    @property
    def processed_file_names(self) -> Union[str, List[str], Tuple]:
        # Only return the main processed file - laplace matrices are handled by global cache
        return [self.processed_file]

    def download(self):
        pass
    
    def _get_or_compute_laplace(self, sample_graph):
        """
        Smart laplace matrix computation with mesh-based caching.
        Checks if a laplace matrix for the same mesh already exists.
        """
        import hashlib
        
        # Create a hash of the mesh geometry (pos + face)
        mesh_data = {
            'pos': sample_graph.pos.cpu().numpy(),
            'face': sample_graph.face.cpu().numpy() if hasattr(sample_graph, 'face') else None
        }
        mesh_hash = hashlib.md5(str(mesh_data).encode()).hexdigest()[:8]
        
        # Check for existing laplace matrix with same mesh hash
        mesh_cache_dir = osp.join(self.root, 'processed', 'mesh_cache')
        os.makedirs(mesh_cache_dir, exist_ok=True)
        
        mesh_laplace_file = osp.join(mesh_cache_dir, f'laplace_{mesh_hash}.pt')
        mesh_d_vector_file = osp.join(mesh_cache_dir, f'd_vector_{mesh_hash}.pt')
        
        def _compute_and_cache():
            print(f"Computing laplace matrix for mesh {mesh_hash}...")
            laplace_matrix, d_vector = compute_discrete_laplace(sample_graph)
            laplace_matrix = laplace_matrix.clone()
            d_vector = d_vector.unsqueeze(dim=-1).clone()
            torch.save(laplace_matrix, mesh_laplace_file)
            torch.save(d_vector, mesh_d_vector_file)
            print(f"✓ Cached laplace matrix for mesh {mesh_hash}")
            return laplace_matrix, d_vector

        if osp.exists(mesh_laplace_file) and osp.exists(mesh_d_vector_file):
            try:
                laplace_matrix = torch.load(mesh_laplace_file, weights_only=False)
                d_vector = torch.load(mesh_d_vector_file, weights_only=False)
                print(f"✓ Found cached laplace matrix for mesh {mesh_hash}")
            except Exception:
                # Corrupted cache → recompute
                laplace_matrix, d_vector = _compute_and_cache()
        else:
            # Compute new laplace matrix
            laplace_matrix, d_vector = _compute_and_cache()
        
        # No need to save dataset-specific files - use global cache directly
        # This eliminates duplication and improves efficiency
        
        return laplace_matrix, d_vector

    def process(self):
        data_list = []
        file_handler = h5py.File(osp.join(self.root, self.raw_files))
        if self.mode == 'flow':
            coarse_pos = file_handler['pos'][:]  # (n, 2)
            mesh = file_handler['mesh'][:]  # (n, 3)
            r = file_handler.attrs['r']
            mu = file_handler.attrs['mu']
            rho = file_handler.attrs['rho']
            node_type = file_handler['node_type']
            inlet_index, cylinder_index, outlet_index, inner_index = \
                node_type['inlet'][:], node_type['cylinder'][:], \
                    node_type['outlet'][:], node_type['inner'][:]
            if self.dirichlet_trans is not None:
                self.dirichlet_trans.set_index(cylinder_index)
            if self.inlet_trans is not None:
                self.inlet_trans.set_index(inlet_index)
            if self.node_type_trans is not None:
                self.node_type_trans.set_type_dict(node_type)
            if self.mask_face_trans is not None:
                self.mask_face_trans.set_cylinder_index(cylinder_index)

            # 修复：从dataset_start开始，使用dataset_used个datasets
            for i in range(self.dataset_start, self.dataset_start + self.dataset_used):
                g = file_handler[str(i)]
                U = g['U']
                dt = g.attrs['dt']
                u_m = g.attrs['u_m']

                # dimensionless
                U = U / u_m
                pos = coarse_pos / (2 * r)
                dt = dt / (2 * r / u_m)

                # to tensor
                U_t = torch.tensor(U, dtype=self.dtype)  # (t, n, d)
                pos_t = torch.tensor(pos, dtype=self.dtype)
                truth_index = torch.arange(pos.shape[0], dtype=torch.long)  # (n,)
                # (n, 1)
                u_m_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * u_m
                dt_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * dt
                r_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * r
                mu_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * mu
                rho_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * rho

                # 窗口生成逻辑：rollout_mode=True时使用连续不重叠窗口，False时使用重叠采样（训练模式）
                if self.rollout_mode:
                    # Rollout模式：窗口连续不重叠，每个窗口从上一个窗口最后一帧+time_stride开始
                    idx = self.time_start
                    while idx + self.window_size * self.time_stride <= min(self.time_start + self.time_used, U_t.shape[0]):
                        # 间隔采样: 每隔time_stride取一个点
                        time_indices = torch.arange(idx, idx + self.window_size * self.time_stride, self.time_stride)
                        y = U_t[time_indices].transpose(0, 1)
                        if self.training:
                            y[:, 0, :] = add_noise(y[:, 0, :], percentage=0.03)
                        data_list.append(Graph(pos=pos_t.clone(), y=y.clone(),
                                               truth_index=truth_index.clone(),
                                               dt=dt_t.clone(), u_m=u_m_t.clone(),
                                               r=r_t.clone(), mu=mu_t.clone(),
                                               rho=rho_t.clone()))
                        # 下一个窗口从当前窗口最后一帧+time_stride开始
                        idx = idx + self.window_size * self.time_stride
                else:
                    # 训练模式：重叠采样，窗口间隔为window_size
                    for idx in torch.arange(self.time_start,
                                            min(self.time_start + self.time_used, U_t.shape[0]),
                                            step=self.window_size):
                        # 考虑stride后的实际时间跨度，同时检查不超过实际数据大小
                        if idx + self.window_size * self.time_stride > U_t.shape[0]:
                            break
                        # 间隔采样: 每隔time_stride取一个点
                        time_indices = torch.arange(idx, idx + self.window_size * self.time_stride, self.time_stride)
                        y = U_t[time_indices].transpose(0, 1)
                        if self.training:
                            y[:, 0, :] = add_noise(y[:, 0, :], percentage=0.03)
                        data_list.append(Graph(pos=pos_t.clone(), y=y.clone(),
                                               truth_index=truth_index.clone(),
                                               dt=dt_t.clone(), u_m=u_m_t.clone(),
                                               r=r_t.clone(), mu=mu_t.clone(),
                                               rho=rho_t.clone()))
        else:  # thermal
            pos = file_handler['pos'][:]  # (n, 2)
            
            # UNIT CONVERSION: HDF5 stores pos in cm, convert to m (SI units)
            # This ensures consistency with all other physical quantities (kappa, h, alpha, etc.)
            pos = pos  # cm → m(新数据集pos单位为m，不需要做转化，旧数据集pos单位为cm，需要做转化)
            
            truth_index = torch.arange(pos.shape[0], dtype=torch.long) # 生成了一个包含所有节点索引的张量。

            # file-level attrs
            # Choose physical properties: prefer constructor-provided values; fallback to HDF5 attrs; then 1.0
            if self.kappa_value is not None:
                kappa = float(self.kappa_value)
            else:
                kappa = file_handler.attrs.get('kappa', 1.0)
            if self.rho_value is not None:
                rho = float(self.rho_value)
            else:
                rho = file_handler.attrs.get('rho', 1.0)
            if self.cp_value is not None:
                cp = float(self.cp_value)
            else:
                cp = file_handler.attrs.get('cp', 1.0)

            # physical nondimensionalization (optional)
            # pos -> pos/L_ref, dt -> dt/t_ref, T -> T/T_ref (if provided)
            # compute alpha_ref regardless for later use in model
            alpha_ref = float(kappa) / (float(rho) * float(cp)) if (rho*cp) != 0 else 1.0

            if self.normalize:
                # L_ref
                if self.l_ref is not None:
                    L_ref = float(self.l_ref)
                else:
                    x_span = float(pos[:, 0].max() - pos[:, 0].min())
                    y_span = float(pos[:, 1].max() - pos[:, 1].min())
                    L_ref = max(x_span, y_span) if max(x_span, y_span) > 0 else 1.0
                pos = pos / L_ref

                # alpha_ref and t_ref
                if self.alpha_ref is not None:
                    alpha_ref = float(self.alpha_ref)
                if self.t_ref is not None:
                    t_ref_val = float(self.t_ref)
                else:
                    t_ref_val = (L_ref ** 2) / alpha_ref if alpha_ref != 0 else 1.0
            else:
                # keep as-is
                L_ref = 1.0
                t_ref_val = 1.0

            # iterate trajectories if multiple groups exist; otherwise use '0',确定要处理的数据组索引
            group_indices = [key for key in file_handler.keys() if key.isdigit()]
            if not group_indices and '0' in file_handler:
                group_indices = ['0']
            group_indices = sorted(group_indices, key=lambda x: int(x))
            if len(group_indices) == 0:
                group_indices = ['0']
            
            # 边界检查：验证请求的group范围是否存在
            required_groups = self.dataset_start + self.dataset_used
            if required_groups > len(group_indices):
                warnings.warn(
                    f"Dataset configuration error: requesting groups [{self.dataset_start}, "
                    f"{self.dataset_start + self.dataset_used - 1}] but only {len(group_indices)} "
                    f"groups available in HDF5 file. Available groups: {group_indices}"
                )

            # 修复索引逻辑：跳过前dataset_start个group，然后使用dataset_used个group
            used_count = 0
            skipped_count = 0
            for i_str in group_indices:
                # 跳过前 dataset_start 个有效group
                if skipped_count < self.dataset_start:
                    g = file_handler[i_str]
                    if 'T' not in g:
                        continue  # 不计入跳过数，因为这个group无效
                    skipped_count += 1
                    continue
                
                # 检查是否已经使用了足够的group
                if used_count >= self.dataset_used:
                    break
                
                g = file_handler[i_str]
                if 'T' not in g:
                    continue
                T = g['T'][:]  # (t, n, 1) -> ndarray for safe arithmetic
                dt = float(self.dt_value) if (self.dt_value is not None) else g.attrs.get('dt', 1.0)

                # nondimensionalize
                if self.normalize and (self.T_ref is not None):
                    T = T / float(self.T_ref)

                # Apply melting point clamp (physical constraint: temperature should not exceed melting point)
                if self.material_liquidus_K is not None:
                    T_melt_normalized = float(self.material_liquidus_K) / float(self.T_ref) if (self.normalize and self.T_ref is not None) else float(self.material_liquidus_K)
                    T = np.clip(T, None, T_melt_normalized)  # Clamp maximum temperature to melting point

                # to tensor
                pos_t = torch.tensor(pos, dtype=self.dtype)
                T_t = torch.tensor(T, dtype=self.dtype)
                # dt需要乘以stride,因为间隔采样后实际时间步长变大
                effective_dt = float(dt) * self.time_stride
                dt_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * (effective_dt / t_ref_val)
                kappa_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(kappa)
                rho_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(rho)
                cp_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(cp)
                # store T_ref if provided (for Rad coefficient), as a per-node column
                T_ref_t = None
                if self.normalize and (self.T_ref is not None):
                    T_ref_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(self.T_ref)
                # always store L_ref used in preprocessing as a per-node column
                L_ref_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(L_ref)
                # always store alpha_ref as a per-node column for (alpha/alpha_ref)
                alpha_ref_t = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(alpha_ref)

                # Optional heat source Q(t,n,1). If present, we will attach the
                # per-window current-step q (aligned with batch.y=target[0]).
                Q_t = None
                if 'Q' in g:
                    try:
                        Q = g['Q'][:]  # (t, n, 1)
                        Q_t = torch.tensor(Q, dtype=self.dtype)
                    except Exception:
                        Q_t = None

                # 窗口生成逻辑：rollout_mode=True时使用连续不重叠窗口，False时使用重叠采样（训练模式）
                if self.rollout_mode:
                    # Rollout模式：窗口连续不重叠，每个窗口从上一个窗口最后一帧+time_stride开始
                    idx = self.time_start
                    while idx + self.window_size * self.time_stride <= min(self.time_start + self.time_used, T_t.shape[0]):
                        # 间隔采样: 每隔time_stride取一个点
                        time_indices = torch.arange(idx, idx + self.window_size * self.time_stride, self.time_stride)
                        y = T_t[time_indices].transpose(0, 1)  # [n, t, 1]
                        data_kwargs = dict(
                            pos=pos_t.clone(), y=y.clone(), truth_index=truth_index.clone(),
                            dt=dt_t.clone(), kappa=kappa_t.clone(), rho=rho_t.clone(), cp=cp_t.clone()
                        )
                        # Attach heat source: support current-step q (Scheme A) and full window q_seq (Sequence Scheme)
                        if Q_t is not None:
                            # q for current step aligns with batch.y = target[0]
                            if Q_t.shape[0] > int(idx):
                                q_cur = Q_t[int(idx)]  # [n, 1]
                                data_kwargs['q'] = q_cur.clone()
                            # q_seq for the full window with stride
                            if idx + self.window_size * self.time_stride <= Q_t.shape[0]:
                                q_seq = Q_t[time_indices]  # [t, n, 1] 使用与y相同的间隔采样
                            else:
                                # 如果超出范围,尝试获取可用的部分
                                valid_indices = time_indices[time_indices < Q_t.shape[0]]
                                if len(valid_indices) > 0:
                                    q_seq = Q_t[valid_indices]
                                else:
                                    q_seq = None
                            if q_seq is not None and q_seq.shape[0] == y.shape[1]:
                                data_kwargs['q_seq'] = q_seq.transpose(0, 1).clone()  # [n, t, 1]
                        # attach Robin BC parameters if provided
                        if self.h_value is not None:
                            data_kwargs['h'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(self.h_value)
                        if self.epsilon_value is not None:
                            data_kwargs['epsilon'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(self.epsilon_value)
                        if self.T_inf_value is not None:
                            T_inf_val = float(self.T_inf_value)
                            if self.normalize and (self.T_ref is not None):
                                T_inf_val = T_inf_val / float(self.T_ref)
                            data_kwargs['T_inf'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * T_inf_val
                        if T_ref_t is not None:
                            data_kwargs['T_ref'] = T_ref_t.clone()
                        data_kwargs['L_ref'] = L_ref_t.clone()
                        data_kwargs['alpha_ref'] = alpha_ref_t.clone()
                        if self.sigma_value is not None:
                            data_kwargs['sigma'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(self.sigma_value)
                        # optional: mark all nodes as robin by default (top surface dataset)
                        data_kwargs['robin_index'] = torch.arange(pos.shape[0], dtype=torch.long)
                        data_list.append(Graph(**data_kwargs)) # 创建 Graph 对象并添加到数据列表
                        # 下一个窗口从当前窗口最后一帧+time_stride开始
                        idx = idx + self.window_size * self.time_stride
                else:
                    # 训练模式：重叠采样，窗口间隔为window_size
                    for idx in torch.arange(self.time_start,
                                            min(self.time_start + self.time_used, T_t.shape[0]),
                                            step=self.window_size):
                        # 考虑stride后的实际时间跨度
                        if idx + self.window_size * self.time_stride > T_t.shape[0]:
                            break
                        # 间隔采样: 每隔time_stride取一个点
                        time_indices = torch.arange(idx, idx + self.window_size * self.time_stride, self.time_stride)
                        y = T_t[time_indices].transpose(0, 1)  # [n, t, 1]
                        data_kwargs = dict(
                            pos=pos_t.clone(), y=y.clone(), truth_index=truth_index.clone(),
                            dt=dt_t.clone(), kappa=kappa_t.clone(), rho=rho_t.clone(), cp=cp_t.clone()
                        )
                        # Attach heat source: support current-step q (Scheme A) and full window q_seq (Sequence Scheme)
                        if Q_t is not None:
                            # q for current step aligns with batch.y = target[0]
                            if Q_t.shape[0] > int(idx):
                                q_cur = Q_t[int(idx)]  # [n, 1]
                                data_kwargs['q'] = q_cur.clone()
                            # q_seq for the full window with stride
                            if idx + self.window_size * self.time_stride <= Q_t.shape[0]:
                                q_seq = Q_t[time_indices]  # [t, n, 1] 使用与y相同的间隔采样
                            else:
                                # 如果超出范围,尝试获取可用的部分
                                valid_indices = time_indices[time_indices < Q_t.shape[0]]
                                if len(valid_indices) > 0:
                                    q_seq = Q_t[valid_indices]
                                else:
                                    q_seq = None
                            if q_seq is not None and q_seq.shape[0] == y.shape[1]:
                                data_kwargs['q_seq'] = q_seq.transpose(0, 1).clone()  # [n, t, 1]
                        # attach Robin BC parameters if provided
                        if self.h_value is not None:
                            data_kwargs['h'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(self.h_value)
                        if self.epsilon_value is not None:
                            data_kwargs['epsilon'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(self.epsilon_value)
                        if self.T_inf_value is not None:
                            T_inf_val = float(self.T_inf_value)
                            if self.normalize and (self.T_ref is not None):
                                T_inf_val = T_inf_val / float(self.T_ref)
                            data_kwargs['T_inf'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * T_inf_val
                        if T_ref_t is not None:
                            data_kwargs['T_ref'] = T_ref_t.clone()
                        data_kwargs['L_ref'] = L_ref_t.clone()
                        data_kwargs['alpha_ref'] = alpha_ref_t.clone()
                        if self.sigma_value is not None:
                            data_kwargs['sigma'] = torch.ones((pos.shape[0], 1), dtype=torch.float32) * float(self.sigma_value)
                        # optional: mark all nodes as robin by default (top surface dataset)
                        data_kwargs['robin_index'] = torch.arange(pos.shape[0], dtype=torch.long)
                        data_list.append(Graph(**data_kwargs)) # 创建 Graph 对象并添加到数据列表
                used_count += 1

        # 检查数据列表是否为空
        if len(data_list) == 0:
            raise ValueError(
                f"No data loaded! Check dataset configuration:\n"
                f"  - dataset_start: {self.dataset_start}\n"
                f"  - dataset_used: {self.dataset_used}\n"
                f"  - time_start: {self.time_start}\n"
                f"  - time_used: {self.time_used}\n"
                f"  - window_size: {self.window_size}\n"
                f"  - time_stride: {self.time_stride}\n"
                f"Ensure HDF5 file has sufficient groups and time steps."
            )
        
        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        # Check if laplace matrix already exists for this mesh
        laplace_matrix, d_vector = self._get_or_compute_laplace(data_list[0])
        for data in data_list:
            data.laplace_matrix = laplace_matrix
            data.d_vector = d_vector
            # optional boundary padding (flow mode)
            if hasattr(data, 'dirichlet_index'):
                data.dirichlet_value = torch.zeros((data.dirichlet_index.shape[0],
                                                    data.y.shape[2]))
            if hasattr(data, 'inlet_index'):
                data.inlet_value = self.inlet_velocity(data.inlet_index, 1.)
            graph_padding(data, clone=True)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    @staticmethod
    def inlet_velocity(inlet_index, u_m):
        u = u_m * torch.ones(inlet_index.shape[0])
        v = torch.zeros_like(u)

        return torch.stack((u, v), dim=-1)  # (m, 2)

    @staticmethod
    def dimensional(U_pred, U_gt, pos, u_m, D):
        """

        Args:
            U_pred (np.ndarray): shape (bn, 2)
            U_gt:
            pos:
            u_m (np.ndarray): shape (bn, 1) :
            D (float):

        Returns:

        """
        U_pred = U_pred * u_m
        U_gt = U_gt * u_m
        pos = pos * D

        return U_pred, U_gt, pos

