import torch
import numpy as np

def loss_fn_maxutil(y_pred, y_true, opts, env):
    y_pred = y_pred + 1e-16 #eps
    capacities = env._capacities
    
    if env._props.capacity_changes:
        y_pred = y_pred.multiply(torch.from_numpy(env._paths_health).unsqueeze(0))
        capacities = np.where(env._edges_health == 0, 1e-16, env._capacities * env._edges_health)
        
    capacities_t = torch.from_numpy(np.expand_dims(capacities, axis=0)).to(env._device)

    paths_weight = torch.transpose(y_pred, 0, 1)
    commodity_total_weight = env._commodities_to_paths.matmul(paths_weight)
    if env._props.capacity_changes: commodity_total_weight = torch.where(commodity_total_weight == 0, torch.tensor(1.0, device=env._device), commodity_total_weight)
    commodity_total_weight = 1.0 / (commodity_total_weight)
    paths_over_total = env._commodities_to_paths.transpose(0,1).matmul(commodity_total_weight)
    paths_split = paths_weight.mul(paths_over_total)
    tmp_demand_on_paths = env._commodities_to_paths.transpose(0,1).matmul(y_true.transpose(0,1))
    demand_on_paths = tmp_demand_on_paths.mul(paths_split)
    flow_on_edges = env._paths_to_edges.transpose(0,1).matmul(demand_on_paths)
    congestion = flow_on_edges.divide(capacities_t.transpose(0,1))
    max_cong, _ = torch.max(congestion, dim=0)

    ret = max_cong.mean()
    ret_val = ret.item()
    ret_val_normalized = torch.where(opts == 0, torch.tensor(1.0, device=env._device), max_cong / opts).mean().item()

    return ret, ret_val, ret_val_normalized
