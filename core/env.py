import torch
import networkx
import numpy as np
from core.utils import load_graph_from_file
from core.consts import EdgeConsts
from core.path_optimizer import PathOptimizer

class Env:
    def __init__(self, props):
        self._props = props
        
        self._device = torch.device("cuda" if torch.cuda.is_available() and not props.cpu else "cpu")
        print("Running on " + ("GPU" if torch.cuda.is_available() and not props.cpu else "CPU"))
        
        self._g = load_graph_from_file(self._props.graph_path, self._props.digraph)
        self._num_nodes = networkx.number_of_nodes(self._g)
        
        self._adj = np.zeros((self._num_nodes, self._num_nodes))
        self._weighted_adj = np.zeros((self._num_nodes, self._num_nodes))
        self._capacities = []
        self._costs = []
        for s in range(self._num_nodes):
            for t in range(self._num_nodes):
                if s == t:
                    continue
                if t in self._g[s]:
                    cap = self._g[s][t][EdgeConsts.CAPACITY_STR]
                    cap *= props.scale_capacities
                    self._adj[s, t] = 1.0
                    self._weighted_adj[s, t] = cap
                    self._capacities.append(cap)
                    self._costs.append(self._g[s][t][EdgeConsts.COST_STR])

        self._num_edges = len(self._capacities)
        np_dtype = np.float64 if props.double_precision else np.float32
        self._capacities = np.array(self._capacities, dtype=np_dtype)
        self._costs = np.array(self._costs, dtype=np_dtype)

        self._optimizer = PathOptimizer(self._adj, self._capacities, self._weighted_adj, self._props)
        
        self._num_commodities = self._optimizer._commodities_to_paths.shape[0]
        
        torch_dtype = torch.float64 if props.double_precision else torch.float32
        ctp_coo = self._optimizer._commodities_to_paths.tocoo()
        self._commodities_to_paths = torch.sparse_coo_tensor(np.vstack((ctp_coo.row, ctp_coo.col)), torch.tensor(ctp_coo.data, dtype=torch_dtype), torch.Size(ctp_coo.shape)).to(self._device)
        pte_coo = self._optimizer._paths_to_edges.tocoo()
        self._paths_to_edges = torch.sparse_coo_tensor(np.vstack((pte_coo.row, pte_coo.col)), torch.tensor(pte_coo.data, dtype=torch_dtype), torch.Size(pte_coo.shape)).to(self._device)

        #edges and paths health (for capacity changes)
        self._edges_health = np.ones(self.get_num_edges(), dtype=np_dtype) if props.capacity_changes else None
        self._paths_health = np.ones(self.get_num_tunnels(), dtype=np_dtype) if props.capacity_changes else None

        #compute min path cost per commodity (for cost inflation)
        paths_costs = self._optimizer._paths_to_edges @ self._costs
        np_commodity_min_path_cost = np.full(self.get_num_commodities(), np.inf, dtype=np_dtype)
        for i in range(self.get_num_commodities()):
            path_indices = self._optimizer._commodities_to_paths.indices[self._optimizer._commodities_to_paths.indptr[i]:self._optimizer._commodities_to_paths.indptr[i+1]]
            if len(path_indices) > 0: np_commodity_min_path_cost[i] = min(paths_costs[path_indices])
        self._commodity_min_path_cost = torch.from_numpy(np_commodity_min_path_cost).unsqueeze(0).transpose(0,1).to(self._device)

        #configuration
        self._config = None

        #additional varibles for some of the loss functions
        self._concurrent_flow_cdf = None
        self._alpha_fairness_count = None
        self._test_idx = None
        self._dm_dataset = None
        self._primary_model = None
        self._secondary_model = None

    def get_num_edges(self):
        return self._num_edges

    def get_num_nodes(self):
        return self._num_nodes
    
    def get_num_commodities(self):
        return self._num_commodities

    def get_num_tunnels(self):
        return self._optimizer._num_paths
