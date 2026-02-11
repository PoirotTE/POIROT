import os
import secrets
import random
import torch
import numpy as np
from core.utils import run_poirot_lp
from core.consts import SOMode

def write_dm_tensor_to_file(dm, f, env, n_writes):
    n_src_nodes, n_dst_nodes, dst_nodes_start_idx, n_commodities = env._optimizer._get_src_dst_range()
    nonzero_indices = torch.nonzero(dm, as_tuple=False).squeeze()

    if env._props.num_regions is not None:
        src = nonzero_indices // n_dst_nodes
        dst = dst_nodes_start_idx + (nonzero_indices % n_dst_nodes)
    else:
        src = nonzero_indices // (n_dst_nodes - 1)
        dst = nonzero_indices % (n_dst_nodes - 1)
        dst = dst_nodes_start_idx + dst + (dst >= src).to(dst.dtype)

    demands = []
    if len(nonzero_indices) == 0:
        print("Warning: Zero Matrix " + str(os.path.basename(f.name)))
        default_dst = '1' if dst_nodes_start_idx == 0 else str(dst_nodes_start_idx)
        demands.append('0 ' + default_dst + ' 0.0')
    else:
        for i in range(len(nonzero_indices)):
            demands.append(' '.join([str(src[i].item()), str(dst[i].item()), repr(dm[nonzero_indices[i]].item())]))
    
    for _ in range(n_writes):
        f.write(','.join(demands) + '\n')

def run_test(inputs, inputs_ext, targets, env, model_fa, model_non_fa):
    #remove edges
    removed_edges = remove_edges(env)

    #generate param files
    dst_dir = os.path.join(env._props.dataset_path, env._props.failures_out_dir_prefix + str(env._props.num_node_failures) + '_' + str(env._props.num_link_failures))
    if env._props.run_oneshot_lp: dst_dir = dst_dir + '_' + str(env._props.obj_weights[0]) + '_' + str(env._props.obj_weights[1])
    if not os.path.exists(dst_dir):
        os.mkdir(dst_dir)
        
    param_file_failures = os.path.join(dst_dir, 'param_failures' + str(env._test_idx) + '.tmp')
    
    #generate the param_failures file
    if env._props.run_poirot_lp:
        with open(param_file_failures, 'w') as f:
            obj_func_str = env._props.opt_function
            if env._props.run_oneshot_lp:
                obj_func_str = obj_func_str + ' ' + str(env._props.obj_weights[0]) + ' ' + str(env._props.obj_weights[1])
            else:
                if obj_func_str.startswith("ONESHOT_"): obj_func_str = obj_func_str[len("ONESHOT_"):]
            f.write(obj_func_str + '\n')
            f.write("REMOVED EDGES: " + ' '.join([str(env._optimizer._edges_map_rev[eid][0]) + ',' + str(env._optimizer._edges_map_rev[eid][1]) + ',' + str(frac) for eid,frac in removed_edges]) + '\n')
            f.write(env._props.graph_path.removesuffix('.pickle.nnet').replace("\\", "/") + '.txt\n')
            f.write(os.path.join(env._props.dataset_path, 'tunnels.txt').replace("\\", "/") + '\n')
            if env._props.failures_input_dir == "":
                prev_dm = env._dm_dataset.get_dm(env._test_idx + (env._props.hist_len - 1))
                write_dm_tensor_to_file(torch.from_numpy(prev_dm).to(env._device), f, env, 1)
                write_dm_tensor_to_file(targets[0], f, env, 1)
            else:
                with open(os.path.join(env._props.failures_input_dir, 'param' + str(env._test_idx) + '.tmp')) as f_in:
                    lines = f_in.read().splitlines()
                    f.write(lines[3] + '\n')
                    f.write(lines[4] + '\n')

        #run POIROT_LP
        poirot_lp_output = run_poirot_lp(param_file_failures, env)
        if poirot_lp_output is None:
            print("ERROR: Test " + str(env._test_idx))
            return 1.0, 1.0, 1.0
    
        f = open(os.path.join(dst_dir, str(env._test_idx) + '.opt'), 'w')
        f.write(''.join(poirot_lp_output) + '\n')
        f.write("REMOVED EDGES: " + ' '.join([str(env._optimizer._edges_map_rev[eid][0]) + ',' + str(env._optimizer._edges_map_rev[eid][1]) + ',' + str(frac) for eid,frac in removed_edges]) + '\n')
        
        opt_modified_graph = None
        for line in poirot_lp_output:
            if line.startswith("Optimal util for actual demand: "):
                opt_modified_graph = float(line[line.find(': ')+1:])

        assert opt_modified_graph is not None
    else:
        opt_modified_graph = 1

    #Run the non-fault-aware POIROT model
    if model_non_fa is not None:
        non_fa_pred = model_non_fa(inputs)
        _, non_fa_test_loss_val, non_fa_test_loss_val_normalized = env._config['loss_fn'](non_fa_pred, targets, torch.tensor([opt_modified_graph], dtype=non_fa_pred.dtype), env)
        f.write('POIROT_NFA_RES: ' + str(non_fa_test_loss_val) + '\n')
        non_fa_test_loss_val_normalized = np.atleast_1d(non_fa_test_loss_val_normalized)
        for res_id in range(len(non_fa_test_loss_val_normalized)):
            f.write('POIROT_NFA_RES_NORMALIZED_' + str(res_id) + ': ' + str(non_fa_test_loss_val_normalized[res_id]) + '\n')

    #Run the fault-aware POIROT model
    if env._props.failures_health_input == 'edges':
        #inputs = torch.cat((inputs, torch.from_numpy(env._edges_health).unsqueeze(0).expand(inputs.shape[0], -1)), dim=1)
        inputs_ext_failures = torch.from_numpy(env._edges_health).unsqueeze(0).expand(inputs.shape[0], -1).to(env._device)
        inputs_ext.insert(0, inputs_ext_failures)
    elif env._props.failures_health_input == 'paths':
        inputs_ext_failures = torch.from_numpy(env._paths_health).unsqueeze(0).expand(inputs.shape[0], -1).to(env._device)
        inputs_ext.insert(0, inputs_ext_failures)
    
    pred = model_fa(inputs, inputs_ext) if len(inputs_ext) > 0 else model_fa(inputs)
    test_loss, test_loss_val, test_loss_val_normalized = env._config['loss_fn'](pred, targets, torch.tensor([opt_modified_graph], dtype=pred.dtype), env)
    
    if env._props.run_poirot_lp:
        f.write('POIROT_RES: ' + str(test_loss_val) + '\n')
        test_loss_val_normalized = np.atleast_1d(test_loss_val_normalized)
        for res_id in range(len(test_loss_val_normalized)):
            f.write('POIROT_RES_NORMALIZED_' + str(res_id) + ': ' + str(test_loss_val_normalized[res_id]) + '\n')
        f.close()
        
    return test_loss, test_loss_val, test_loss_val_normalized

def remove_edges(env):
    
    if not hasattr(remove_edges, 'initialzied'):
        remove_edges.initialzied = False

    if not remove_edges.initialzied:
        remove_edges.prng = random.Random(env._props.failures_rand_seed) if env._props.so_mode == SOMode.TEST else random.Random()
        remove_edges.path_to_edges_csc = env._optimizer._paths_to_edges.tocsc()
        if env._props.failure_scenarios_file_name is not None:
            print("[+] Loading Failure Scenarios")
            remove_edges.failure_scenarios = []
            remove_edges.scenarios_info = {}
            with open(env._props.failure_scenarios_file_name) as f:
                lines = f.read().splitlines()
                for line in lines:
                    if line == "NO_FAILURES": continue
                    failures = set()
                    failed_links = line.split(' ')
                    for failed_link in failed_links:
                        src, dst, pf = failed_link.split(',')
                        eid = env._optimizer._edges_map[(int(src), int(dst))]
                        failures.add((eid, float(pf)))
                    remove_edges.failure_scenarios.append(failures)

        else:        
            print("Start preprocessing")
            #find edges that can be removed
            can_be_removed_edges_dict = {}
            cant_be_removed_edges_dict = {}
            for eid in range(env.get_num_edges()):
                if eid in cant_be_removed_edges_dict or eid in can_be_removed_edges_dict: continue #already tested
                op_dir_eid = env._optimizer._edge_to_op_dir[eid]
                eid_paths = set(remove_edges.path_to_edges_csc.indices[remove_edges.path_to_edges_csc.indptr[eid]:remove_edges.path_to_edges_csc.indptr[eid+1]])
                op_dir_eid_paths = set(remove_edges.path_to_edges_csc.indices[remove_edges.path_to_edges_csc.indptr[op_dir_eid]:remove_edges.path_to_edges_csc.indptr[op_dir_eid+1]]) if op_dir_eid is not None else set()
                edge_paths = eid_paths.union(op_dir_eid_paths)
                for cid in range(env.get_num_commodities()):
                    cid_paths_start_idx = env._optimizer._commodities_to_paths.indptr[cid]
                    cid_paths_end_idx = env._optimizer._commodities_to_paths.indptr[cid+1]
                    cid_path_indices = env._optimizer._commodities_to_paths.indices[cid_paths_start_idx:cid_paths_end_idx]
                    if len(cid_path_indices) > 0 and all(p in edge_paths for p in cid_path_indices):
                        cant_be_removed_edges_dict[eid] = 1
                        if op_dir_eid is not None: cant_be_removed_edges_dict[op_dir_eid] = 1
                        break
                
                if eid in cant_be_removed_edges_dict: continue
                        
                can_be_removed_edges_dict[eid] = 1
                if op_dir_eid is not None: can_be_removed_edges_dict[op_dir_eid] = 1
            
            remove_edges.can_be_removed_edges = list(can_be_removed_edges_dict.keys())

            print("End preprocessing")
            print("CAN BE REMOVED:", len(can_be_removed_edges_dict))
            print("CANT BE REMOVED:", len(cant_be_removed_edges_dict))

        remove_edges.initialzied = True

    #Initialize
    env._edges_health.fill(1)
    env._paths_health.fill(1)

    removed_edges = set()
    if env._props.failure_scenarios_file_name is not None:
        scenario_id = remove_edges.prng.randrange(len(remove_edges.failure_scenarios))
        removed_edges = remove_edges.failure_scenarios[scenario_id].copy()
        if scenario_id in remove_edges.scenarios_info:
            env._edges_health = remove_edges.scenarios_info[scenario_id]['edges'].copy()
            env._paths_health = remove_edges.scenarios_info[scenario_id]['paths'].copy()
            return removed_edges
        
        for eid, frac in removed_edges:
            eid_paths = remove_edges.path_to_edges_csc.indices[remove_edges.path_to_edges_csc.indptr[eid]:remove_edges.path_to_edges_csc.indptr[eid+1]]
            env._edges_health[eid] = 1.0 - frac
            env._paths_health[eid_paths] = np.minimum(env._paths_health[eid_paths], 1.0 - frac)
        
        remove_edges.scenarios_info[scenario_id] = {}
        remove_edges.scenarios_info[scenario_id]['edges'] = env._edges_health.copy()
        remove_edges.scenarios_info[scenario_id]['paths'] = env._paths_health.copy()
        
        return removed_edges
    
    if env._props.num_node_failures > 0:
        n_nodes, _, _, _ = env._optimizer._get_src_dst_range()
        nodes_to_remove = secrets.SystemRandom().sample(range(n_nodes), env._props.num_node_failures)
        for node_idx in nodes_to_remove:
            for eid in env._optimizer._nodes_to_edges_map[node_idx]:
                if (eid, 1.0) in removed_edges: continue
                removed_edges.add((eid, 1.0))
                eid_paths = remove_edges.path_to_edges_csc.indices[remove_edges.path_to_edges_csc.indptr[eid]:remove_edges.path_to_edges_csc.indptr[eid+1]]
                env._edges_health[eid] = 0.0
                env._paths_health[eid_paths] = 0.0
        return removed_edges

    #Find edges to remove
    if env._props.num_link_failures > 0:
        found = False
        while found == False:
            removed_edges.clear()
            n_removed = 0
            while n_removed < env._props.num_link_failures:
                idx = secrets.randbelow(len(remove_edges.can_be_removed_edges))
                eid = remove_edges.can_be_removed_edges[idx]
                if eid not in removed_edges:
                    n_removed += 1
                    frac = 1.0
                    removed_edges.add((eid, frac))
                    op_dir_eid = env._optimizer._edge_to_op_dir[eid]
                    if op_dir_eid is not None:
                        assert op_dir_eid not in removed_edges
                        removed_edges.add((op_dir_eid, frac))
            
            for eid, frac in removed_edges:
                eid_paths = remove_edges.path_to_edges_csc.indices[remove_edges.path_to_edges_csc.indptr[eid]:remove_edges.path_to_edges_csc.indptr[eid+1]]
                env._edges_health[eid] = 1.0 - frac
                env._paths_health[eid_paths] = np.minimum(env._paths_health[eid_paths], 1.0 - frac)
                
            found = True
            #verify that there is at least one tunnel for each pair of nodes
            #for cid in range(env.get_num_commodities()):
            #    cid_paths_start_idx = env._optimizer._commodities_to_paths.indptr[cid]
            #    cid_paths_end_idx = env._optimizer._commodities_to_paths.indptr[cid+1]
            #    cid_path_indices = env._optimizer._commodities_to_paths.indices[cid_paths_start_idx:cid_paths_end_idx]
            #    if len(cid_path_indices) > 0 and all(p in removed_paths for p in cid_path_indices):
            #        found = False
            #        break
        return removed_edges

    if env._props.failures_from_param_files:
        param_file_name = os.path.join(env._props.failures_from_param_files, 'param_failures' + str(env._test_idx) + '.tmp')
        with open(param_file_name) as f:
            for line in f:
                l = line.strip()
                if l.startswith('REMOVED EDGES: '):
                    failures = l.split(' ')[2:]
                    with open(os.path.join(env._props.failures_from_param_files, 'POIROT_failures_' + str(env._test_idx) + '.tmp'), 'w') as f_out:
                        for failure in failures:
                            src, dst, frac = failure.split(',')
                            f_out.write(src + ',' + dst + ',' + frac + ' ')
                            eid = env._optimizer._edges_map[(int(src),int(dst))]
                            removed_edges.add((eid, float(frac)))
        
        for eid, frac in removed_edges:
            eid_paths = remove_edges.path_to_edges_csc.indices[remove_edges.path_to_edges_csc.indptr[eid]:remove_edges.path_to_edges_csc.indptr[eid+1]]
            env._edges_health[eid] = 1.0 - frac
            env._paths_health[eid_paths] = np.minimum(env._paths_health[eid_paths], 1.0 - frac)

        return removed_edges

    return removed_edges
