import os
import numpy as np
import networkx as nx
import tqdm
from itertools import islice
from collections import defaultdict
from scipy.sparse import csr_matrix, lil_matrix
from core.consts import OptConsts

class PathOptimizer:

    def __init__(self, adj, c_vec, w_adj, props=None):
        self.props = props
        self._c = c_vec
        self._adj = adj
        self._w_adj = w_adj
        self._set_edges_map()
        self._num_edges = np.int32(np.sum(adj))
        self._num_nodes = adj.shape[0]
        self._init(adj, c_vec)

    def _paths_from_file(self):
        print('[+] Loading tunnels')
        paths_file = os.path.join(self.props.dataset_path, self.props.paths_file)
        pij = defaultdict(list)
        pid = 0
        with open(paths_file, 'r') as f:
            lines = sorted(f.readlines())
            lines_dict = {line.split(":")[0] : line for line in lines if line.strip() != ""}
            n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = self._get_src_dst_range()
            for src in range(n_src_nodes):
                for dst in range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes):
                    if src == dst:
                        continue
                    try:
                        if "%d %d" % (src, dst) in lines_dict:
                            line = lines_dict["%d %d" % (src, dst)].strip()
                        else:
                            line = [l for l in lines if l.startswith("%d %d:" % (src, dst))]
                            if line == []:
                                continue
                            line = line[0]
                            line = line.strip()
                        if not line: continue
                        i,j = list(map(int, line.split(":")[0].split(" ")))
                        paths = line.split(":")[1].split(",")
                        if paths[0] == '': continue #no tunnels
                        for p_ in paths:
                            node_list = list(map( int, p_.split("-")))
                            pij[(i, j)].append(self._to_path(node_list))
                            pid += 1
                    except Exception as e:
                        print(e)
                        import pdb; pdb.set_trace()
        return pij
    
    def _to_path(self, node_list):
        return [(v1, v2) for v1, v2 in zip(node_list, node_list[1:])]

    def _k_shortest_paths(self, G, source, target, k, weight=None):
        return list(islice(nx.shortest_simple_paths(G, source, target, weight=weight), k))

    def _paths_from_ksp(self):
        print('[+] Finding K shortest paths')
        g = nx.from_numpy_array(self._adj, create_using=nx.DiGraph)
        pij = defaultdict(list)

        with open('tunnels.txt', 'w') as f:
            n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = self._get_src_dst_range()
            for src in tqdm.tqdm(range(n_src_nodes)):
                for dst in tqdm.tqdm(range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes)):
                    if src == dst:
                        continue
                    try:
                        all_paths = self._k_shortest_paths(g, src, dst, self.props.num_tunnels)
                        f.write('%d %d:' % (src, dst))
                        tunnel_string = ','.join(['-'.join([str(_) for _ in i]) for i in all_paths])
                        f.write(tunnel_string + '\n')
                        pij[(src, dst)] = [self._to_path(all_paths[i]) for i in range(self.props.num_tunnels)]
                    except:
                        pij[(src, dst)] = [self._to_path(all_paths[i]) for i in range(len(all_paths))]

        return pij

    # k shortest paths using weighted yen's algorithm
    def _paths_from_ksp_weighted(self):
        print('[+] Finding Weighted K shortest paths')
        # get 1/adj to get inverse capacities
        inv_adj = np.reciprocal(self._w_adj)

        # zero out infinity which caused from 1/0 for edges that don't exist
        inv_adj[np.where(inv_adj == np.inf)] = 0

        # add constant
        inv_adj[np.where(inv_adj != 0)] += 200

        # create graph
        g = nx.from_numpy_array(inv_adj, create_using=nx.DiGraph)
        pij = defaultdict(list)

        n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = self._get_src_dst_range()
        for src in tqdm.tqdm(range(n_src_nodes)):
            for dst in tqdm.tqdm(range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes)):
                if src == dst:
                    continue
                try:
                    all_paths = self._k_shortest_paths(g, src, dst, self.props.num_tunnels, weight='weight')
                    pij[(src, dst)] = [self._to_path(all_paths[i]) for i in range(self.props.num_tunnels)]
                except:
                    pij[(src, dst)] = [self._to_path(all_paths[i]) for i in range(len(all_paths))]

        return pij

    def _paths_from_sp(self):
        print('[+] Finding edge-disjoint paths')
        g = nx.from_numpy_array(self._adj, create_using=nx.DiGraph)
        
        pij = defaultdict(list)
        
        n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = self._get_src_dst_range()
        with open("tunnels.txt", "w") as f:
            for src in range(n_src_nodes):
                for dst in range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes):
                    if src == dst:
                        continue
                    num_tunnels = self.props.num_tunnels
                    paths = []
                    g_ = g.copy()
                    for _ in range(num_tunnels):
                        if nx.has_path(g_, src, dst):
                            node_list = nx.shortest_path(g_, src, dst)
                            path = self._to_path(node_list)
                            paths.append(path)
                            if (self.props.paths_from == OptConsts.PATHS_FROM_SHORTEST_PATHS_NODE_TO_NODE and 
                                    self.props.num_regions > 0 and path[-1][1] >= dst_nodes_start_idx and len(path) > 1):
                                g_.remove_edges_from(path[:-1])
                            else:
                                g_.remove_edges_from(path)
                        else:
                            break
                            import pdb; pdb.set_trace()
                    
                    pij[(src, dst)] = paths
                    f.write('%d %d:' % (src, dst))
                    tunnel_string = ','.join(['-'.join([str(_[0]) for _ in i] + [str(i[-1][1])]) for i in paths]) #todo - add last
                    f.write(tunnel_string + '\n')
        return pij

    def _paths_from_flow(self):
        print('[+] Finding paths (flow)')
        def traverse(g, used_edges, src, dst):
            path = []
            if src==dst: return path
            else:
                for neigh,v in g[src].items():
                    if (src,neigh) not in used_edges:
                        if v>0:
                            e = (src,neigh)
                            path.append(e)
                            used_edges.add(e)
                            return path+traverse(g, used_edges, neigh, dst)
        
        g = nx.from_numpy_array(self._adj, create_using=nx.DiGraph)
        nx.set_edge_attributes(g,'capacity',{e:1 for e in g.edges()})
        
        
        pij = defaultdict(list)
        n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = self._get_src_dst_range()
        for src in range(n_src_nodes):
            for dst in range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes):
                if src==dst: continue
                num_tunnels = self.props.num_tunnels
                paths = []
                flow, g_flow = nx.maximum_flow(g,src,dst)
                assert flow >= num_tunnels
                used_edges = set()
                for _ in range(num_tunnels):
                    # now convert maxflow into edge disjoint paths
                    p = traverse(g_flow,used_edges,src,dst)
                    paths.append(p)
                pij[(src,dst)] = paths
        return pij
    
    def _init(self, adj, c_vec):
        if self.props.paths_from == OptConsts.PATHS_FROM_FILE:
            pij = self._paths_from_file()
        elif self.props.paths_from == OptConsts.PATHS_FROM_K_SHORTEST_PATHS:
            pij = self._paths_from_ksp()
        elif self.props.paths_from == OptConsts.PATHS_FROM_K_WEIGHTED_SHORTEST_PATHS:
            pij = self._paths_from_ksp_weighted()
        elif self.props.paths_from == OptConsts.PATHS_FROM_SHORTEST_PATHS or self.props.paths_from == OptConsts.PATHS_FROM_SHORTEST_PATHS_NODE_TO_NODE:
            pij = self._paths_from_sp()    
        elif self.props.paths_from == OptConsts.PATHS_FROM_FLOW: 
            pij = self._paths_from_flow()    

        all_paths, num_paths = self._nodes_to_edges(pij)
        self._paths_to_edges = csr_matrix(all_paths)
        self._num_paths = num_paths
        self._pij = pij
        self._make_paths_params()

    def _make_paths_params(self):
        #commodities_to_paths = np.zeros((self._num_nodes * (self._num_nodes - 1),
        #                                 self._num_paths))
        
        n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = self._get_src_dst_range()

        commodities_to_paths = lil_matrix((n_commodities, self._num_paths), dtype=bool)
        commodities_path_cntr = np.zeros((n_commodities, ))
        commid = 0
        pathid = 0
        for src in range(n_src_nodes):
            for dst in range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes):
                if src == dst:
                    continue
                for _ in self._pij[(src, dst)]:
                    commodities_to_paths[commid, pathid] = 1
                    commodities_path_cntr[commid] += 1
                    pathid += 1
                commid += 1 
        
        self._commodities_to_paths = csr_matrix(commodities_to_paths)
        self._commodities_path_counter = commodities_path_cntr
    

    def _set_edges_map(self):
        eid = 0
        self._edges_map = {}
        self._edges_map_rev = {}
        self._nodes_to_edges_map = defaultdict(set)
        for i in range(self._adj.shape[0]):
            for j in range(self._adj.shape[1]):
                if self._adj[i, j] == 1:
                    self._edges_map[(i, j)] = eid
                    self._edges_map_rev[eid] = (i, j)
                    self._nodes_to_edges_map[i].add(eid)
                    self._nodes_to_edges_map[j].add(eid)
                    eid += 1
        
        self._edge_to_op_dir = {}
        for id in self._edges_map:
            self._edge_to_op_dir[self._edges_map[id]] = self._edges_map[(id[1],id[0])] if (id[1],id[0]) in self._edges_map else None

    def _nodes_to_edges(self, paths):
        #paths_arr = []
        num_paths = 0
        n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = self._get_src_dst_range()
        for i in range(n_src_nodes):
            for j in range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes):
                if i == j: continue
                num_paths += len(paths[(i,j)])
        
        paths_to_edges = lil_matrix((num_paths, self._num_edges), dtype=bool)
        commodities = []
        self._path_to_commodity = dict()
        self._path_to_idx = dict()
        cntr = 0
        for i in range(n_src_nodes):
            for j in range(dst_nodes_start_idx, dst_nodes_start_idx + n_dst_nodes):
                if i == j:
                    continue
                idx = 0
                for p in paths[(i, j)]:
                    p_ = [self._edges_map[e] for e in p]
                    #p__ = np.zeros((int(self._num_edges),))
                    for k in p_:
                        #p__[k] = 1
                        paths_to_edges[cntr, k] = 1
                    #paths_arr.append(p__)
                    self._path_to_commodity[cntr] = (i, j)
                    self._path_to_idx[cntr] = idx
                    cntr += 1
                    idx += 1
                    commodities.append((i, j))
        return paths_to_edges, num_paths

    def _get_src_dst_range(self):
        if self.props.num_regions is not None:
            n_src_nodes = self._num_nodes - self.props.num_regions
            n_dst_nodes = self.props.num_regions
            dst_nodes_start_idx = self._num_nodes - self.props.num_regions
            n_commodities = (self._num_nodes - self.props.num_regions) * self.props.num_regions
        else:
            n_src_nodes = self._num_nodes
            n_dst_nodes = self._num_nodes
            dst_nodes_start_idx = 0
            n_commodities = self._num_nodes * (self._num_nodes - 1)

        return n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities
    