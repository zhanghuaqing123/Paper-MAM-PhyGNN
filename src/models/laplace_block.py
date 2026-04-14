import torch
import torch.nn as nn

from .mpnn_block import MPNNLayer


class LaplaceBlock(nn.Module):
    def __init__(self, enc_dim, h_dim, out_dim):
        super(LaplaceBlock, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(enc_dim, h_dim),
            nn.ELU(),
            nn.Linear(h_dim, h_dim)
        )
        self.processor = LaplaceProcessor(
            mpnn_layers=[
                [h_dim * 2 + 3, h_dim, h_dim],
                [h_dim * 2, h_dim, h_dim]
            ],
            mpnn_num=3
        )
        self.decoder = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ELU(),
            nn.Linear(h_dim, out_dim)
        )

    def cal_mesh_laplace(self, graph):
        """
        Compute Laplace operator for batched graphs.
        Optimized to avoid huge block_diag matrix (saves 80%+ memory).
        
        Original: block_diag creates (batch_size*n, batch_size*n) matrix → O(batch²·n²) memory
        Optimized: loop over batch → O(batch·n²) memory
        """
        # Handle both list and stacked tensor formats from DataLoader
        if isinstance(graph.laplace_matrix, list):
            laplace_matrices = graph.laplace_matrix
        else:
            # If batching stacked them as (batch_size, n, n), unbind to list
            laplace_matrices = list(graph.laplace_matrix.unbind(dim=0))
        
        # Get batch assignment for each node
        batch_size = len(laplace_matrices)
        batch_ids = graph.batch  # (total_nodes,) tensor indicating which graph each node belongs to
        
        # Compute Laplace for each graph separately and concatenate
        laplace_list = []
        for i in range(batch_size):
            # Get nodes belonging to graph i
            mask = (batch_ids == i)
            n_nodes = mask.sum().item()
            
            # Extract y values for this graph
            y_i = graph.y[mask]  # (n_nodes, d)
            
            # Apply Laplace matrix: L_i @ y_i
            laplace_i = laplace_matrices[i] @ y_i  # (n_nodes, d)
            laplace_list.append(laplace_i)
        
        # Concatenate results back to (total_nodes, d)
        laplace = torch.cat(laplace_list, dim=0)
        return laplace

    def forward(self, graph):
        h = self.encoder(torch.cat((graph.y, graph.pos), dim=-1))
        edge_attr = graph.edge_attr[:, :3]
        h = self.processor(h, edge_attr, graph.edge_index)
        out = self.decoder(h)
        out = graph.d_vector * out

        out = out + self.cal_mesh_laplace(graph)
        return out
        # return self.cal_mesh_laplace(graph)

    def count_parameters(self):
        return sum([param.nelement() for param in self.parameters()])


class LaplaceProcessor(nn.Module):
    def __init__(self, mpnn_layers, mpnn_num):
        super(LaplaceProcessor, self).__init__()
        self.phi_layers = mpnn_layers[0]
        self.gamma_layers = mpnn_layers[1]
        self.mpnn_num = mpnn_num
        self.nets = self.build_block()

    def build_block(self):
        nets = nn.ModuleList()
        for i in range(self.mpnn_num):
            nets.append(MPNNLayer(self.phi_layers, self.gamma_layers))
        return nets

    def forward(self, h, edge_attr, edge_index):
        """
        :param graph: Data(y=[bxn, 2], pos=[bxn, 2], edge_index=[2, bxn], batch=[bxn])
        :return:
        """
        for mpnn in self.nets:
            h = h + mpnn(h, edge_attr, edge_index)
        return h  # [bxn, features]

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())
