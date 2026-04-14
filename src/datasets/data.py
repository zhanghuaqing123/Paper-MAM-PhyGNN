from torch_geometric.data import Data
from typing import Any


class Graph(Data):
    def __inc__(self, key: str, value: Any, *args, **kwargs) -> Any:
        # 对指向节点的索引张量进行批量偏移，使 batch_size>1 时索引正确
        if key in (
            'truth_index',
            'dirichlet_index', 'inlet_index',
            'neumann_src_index', 'neumann_tgt_index',
            'periodic_src_index', 'periodic_tgt_index',
            'robin_index',
        ):
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key: str, value: Any, *args, **kwargs) -> Any:
        if key == 'laplace_matrix':
            return None
        else:
            return super().__cat_dim__(key, value, *args, **kwargs)