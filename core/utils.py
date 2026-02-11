import os
import numpy as np
import networkx
import statistics
from collections import OrderedDict
import glob
from subprocess import PIPE, Popen
import time
from core.consts import EdgeConsts
import zipfile

def load_graph_from_file(g_name, is_directed_graph):
    print("[+] Loading topology")
    with open(g_name, 'r') as f:

        links = OrderedDict()
        for line in f:
            line = line.strip()
            if not line: continue
            u, v, cap, *additional_info = map(float, line.strip().split(','))
            cost = additional_info[0] if len(additional_info) > 0 else None
            links[(u,v)] = (cap, cost)
        
        nodes = set()
        edges = []
        for (u, v), (cap, cost) in links.items():
            assert cap > 0
            nodes.add(u)
            nodes.add(v)
            edges.append((u, v, {EdgeConsts.CAPACITY_STR:cap,
                                 EdgeConsts.COST_STR:cost}))

            if is_directed_graph == False and (v, u) not in links:
                edges.append((v, u, {EdgeConsts.CAPACITY_STR:cap,
                                     EdgeConsts.COST_STR:cost}))

        g_new = networkx.DiGraph()
        g_new.add_nodes_from(list(nodes))
        g_new.add_edges_from(edges)

    return g_new

def read_dms_from_file(props, dms_file):
    dms = None
    np_type = np.float64 if props.double_precision else np.float32
    
    if dms_file.endswith('.hist'):
        dms = np.loadtxt(dms_file, ndmin=2, dtype=np_type)
    else:
        assert dms_file.endswith('.zip')
        with zipfile.ZipFile(dms_file, 'r') as zip_handler:
            with zip_handler.open(os.path.splitext(os.path.basename(dms_file))[0] + '.hist', 'r') as f:
                dms = np.loadtxt(f, ndmin=2, dtype=np_type)

    return dms

def load_dms_from_files(props, env, is_test):
    dir_name = props.test_tms_dir if is_test else props.train_tms_dir
    print('[+] Loading ' + dir_name + ' DMs')
    dms_dir_full_path = os.path.join(props.dataset_path, dir_name)
    hist_files = sorted(glob.glob(os.path.join(dms_dir_full_path, '*.hist')) + glob.glob(os.path.join(dms_dir_full_path, '*.zip')))
    n_nodes = env.get_num_nodes()

    dms_list = []
    opts_list = []
    for hist_file in hist_files:
        tmp_dms = read_dms_from_file(props, hist_file)
        n_dms = tmp_dms.shape[0]
        if props.num_regions is not None:
            n_sending_nodes = n_nodes - props.num_regions
            n_regions = props.num_regions
            tmp_dms = tmp_dms.reshape(n_dms, n_nodes, n_nodes)[:,:n_sending_nodes,n_sending_nodes:].reshape(n_dms, n_sending_nodes*n_regions)
        else:
            dm_mask = np.ones(n_nodes*n_nodes, dtype=bool)
            dm_mask[np.eye(n_nodes).flatten() == 1] = False
            tmp_dms = tmp_dms[:,dm_mask]
        
        if props.scale_dms != 1.0:
            tmp_dms *= props.scale_dms

        dms_list.append(tmp_dms)

        #read the opts
        opt_file = os.path.splitext(hist_file)[0] + '.opt'
        tmp_opts = np.loadtxt(opt_file, ndmin=1)
        opts_list.append(tmp_opts)
        assert n_dms == tmp_opts.size


    dms = np.concatenate(dms_list) #n_dms x (n_sending_nodes*n_regions)
    dms = dms.reshape(-1)
    opts = np.concatenate(opts_list)

    return dms, opts

def print_stats_to_file(f, title, arr, rev):
    sort_indices = np.argsort(arr) if rev == False else np.argsort(arr)[::-1]

    f.write(title + ':\n')
    f.write('Average: ' + str(statistics.mean(arr)) + '\n')
    f.write('Median: ' + str(arr[sort_indices[int(len(arr)*0.5)]]) + '\n')
    p_to_print = [('P1', 0.01), ('P5', 0.05), ('P10', 0.10), ('P25', 0.25), ('P75', 0.75), ('P90', 0.90), ('P95', 0.95), ('P99', 0.99)]
    for p in p_to_print:
        idx = sort_indices[int(len(arr)*p[1])]
        f.write(p[0] + ': ' + str(arr[idx]) + ' IDX=' + str(idx) + '\n')
    f.write('\n')

def run_poirot_lp(param_file_name, env):
    n_tries = 0
    while True: 
        process = Popen([env._props.poirot_lp_loc] + [param_file_name], stdout=PIPE, stderr=PIPE)
        stdout, stderr = process.communicate()
        stdout = stdout.decode('utf-8')
        stderr = stderr.decode('utf-8')

        if stderr.strip() == "": break
        
        if 'optimze' in stderr.strip():
            #print(stderr.strip())
            print("Error: Optimize: " + param_file_name)
            return None
            
        nerr = 0
        for e in stderr.strip().split('\n'):
            if not e.startswith('WARNING:'): nerr += 1

        if nerr == 0: break #no error, only warnings
    
        print(stderr.strip())
        if n_tries >= 20: return None
        n_tries += 1
        time.sleep(10)
        continue

    return stdout.strip().split('\n')
