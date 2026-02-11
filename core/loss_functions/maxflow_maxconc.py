import torch
import numpy as np
from core.consts import SOMode

def loss_fn_maxflow_maxconc(y_pred_batch, y_true_batch, opts, env):
    losses = []
    loss_vals = []
    loss_vals_normalized = []
    batch_size = y_pred_batch.shape[0]
    
    for i in range(batch_size):
        y_pred = y_pred_batch[[i]]
        y_true = y_true_batch[[i]]
        opt = opts[[i]].item()
        
        y_pred = y_pred + 0.1 #ELU
        edges_weight = env._paths_to_edges.transpose(0,1).matmul(torch.transpose(y_pred, 0, 1))
        alpha = torch.max(edges_weight.divide(torch.tensor(np.array([env._capacities]), device=env._device).transpose(0,1)))
        max_flow_on_tunnel = y_pred / alpha
        max_flow_per_commodity = env._commodities_to_paths.matmul(max_flow_on_tunnel.transpose(0,1))

        if env._props.opt_function == "MAXFLOW": #MAX FLOW
            max_mcf = torch.sum(torch.minimum(max_flow_per_commodity.transpose(0,1), y_true))
            
            loss = -max_mcf
            loss_val = max_mcf.item()
            loss_val_normalized = 1.0 if opt == 0.0 else max_mcf.item()/opt #SizeConsts.BPS_TO_GBPS(opt)
        
        elif env._props.opt_function == "MAXCONC": #MAX CONCURRENT FLOW
            actual_flow_per_commodity = torch.minimum(max_flow_per_commodity.transpose(0,1), y_true)
            max_concurrent_vec = torch.full_like(actual_flow_per_commodity, fill_value=1.0)
            mask = y_true != 0
            max_concurrent_vec[mask] = actual_flow_per_commodity[mask].divide(y_true[mask])
            max_concurrent = torch.min(max_concurrent_vec)
            
            loss = -max_concurrent
            loss_val = max_concurrent.item()
            loss_val_normalized = 1.0 if opt == 0.0 else max_concurrent.item()/opt
                
            #update concurrent flow statistics
            if env._concurrent_flow_cdf is not None:
                curr_dm_conc_flow_cdf = [0]*len(env._concurrent_flow_cdf)
                for j in range(env.get_num_commodities()):
                    allocated = max_flow_per_commodity[j][0].item()
                    actual = y_true[0][j].item()
                    curr_dm_conc_flow_cdf[j] = 1.0 if actual == 0 else min(1.0, allocated / actual)
                curr_dm_conc_flow_cdf.sort()
                
                for j in range(len(curr_dm_conc_flow_cdf)):
                    env._concurrent_flow_cdf[j] += curr_dm_conc_flow_cdf[j]
        else:
            assert False
        
        losses.append(loss)
        loss_vals.append(loss_val)
        loss_vals_normalized.append(loss_val_normalized)

    ret = sum(losses) / len(losses)
    if ret.item() != 0: ret = -ret / ret.item()
    ret_val = sum(loss_vals) / len(loss_vals)
    ret_val_normalized = sum(loss_vals_normalized) / len(loss_vals_normalized)
    
    return ret, ret_val, ret_val_normalized
