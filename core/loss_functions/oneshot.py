import torch
import numpy as np
from core.consts import SOMode

#Min Cost is approximated by sigma{f_e / c_e}
def loss_fn_oneshot_maxflow_mincost_approx(y_pred_batch, y_true_batch, opts, env):
    losses = []
    loss_vals = []
    loss_vals_normalized = []
    batch_size = y_pred_batch.shape[0]
    
    maxflow_weight = env._props.obj_weights[0]
    mincost_weight = env._props.obj_weights[1]

    for i in range(batch_size):
        y_pred = y_pred_batch[[i]]
        y_true = y_true_batch[[i]]
        opt = opts[[i]].item()
        
        y_pred = y_pred + 0.1 #ELU

        capacities = env._capacities
        if env._props.capacity_changes:
            y_pred = y_pred.multiply(torch.as_tensor(env._paths_health, device=env._device).unsqueeze(0))
            capacities = np.where(env._edges_health == 0, 1e-16, env._capacities * env._edges_health)

        capacities_t = torch.as_tensor(capacities, device=env._device).unsqueeze(1)
        costs_t = torch.as_tensor(env._costs, device=env._device).unsqueeze(1)
        
        edges_weight = env._paths_to_edges.transpose(0,1).matmul(torch.transpose(y_pred, 0, 1))
        alpha = torch.max(edges_weight.divide(capacities_t))
        max_flow_on_tunnel = y_pred / alpha
        max_flow_per_commodity = env._commodities_to_paths.matmul(max_flow_on_tunnel.transpose(0,1))
        actual_flow_per_commodity = torch.minimum(max_flow_per_commodity.transpose(0,1), y_true)
        max_mcf = torch.sum(actual_flow_per_commodity)
        
        #Min-Cost
        paths_weight = torch.transpose(y_pred + 1e-16, 0, 1)
        commodity_total_weight = env._commodities_to_paths.matmul(paths_weight)
        paths_over_total = env._commodities_to_paths.transpose(0,1).matmul(1.0 / commodity_total_weight)
        paths_split = paths_weight.mul(paths_over_total)
        tmp_demand_on_paths = env._commodities_to_paths.transpose(0,1).matmul(actual_flow_per_commodity.transpose(0,1))
        demand_on_paths = tmp_demand_on_paths.mul(paths_split)
        
        if env._props.so_mode == SOMode.TEST:
            flow_on_edges = env._paths_to_edges.transpose(0,1).matmul(demand_on_paths)
            costs = flow_on_edges.multiply(costs_t)
            total_cost = torch.sum(costs)
        else:
            paths_cost = env._paths_to_edges.matmul(costs_t)
            total_cost = torch.sum(demand_on_paths.mul(1.0 / paths_cost))

        loss = -maxflow_weight*max_mcf - mincost_weight*total_cost
        loss_val = max_mcf.item()
        loss_val_normalized = np.array([1.0 if opt == 0.0 else max_mcf.item()/opt, max_mcf.item(), total_cost.item(), -loss_val])
        
        losses.append(loss)
        loss_vals.append(loss_val)
        loss_vals_normalized.append(loss_val_normalized)

    ret = sum(losses) / len(losses)
    if ret.item() != 0: ret = -ret / ret.item()
    ret_val = sum(loss_vals) / len(loss_vals)
    ret_val_normalized = sum(loss_vals_normalized) / len(loss_vals_normalized)
    
    return ret, ret_val, ret_val_normalized

def loss_fn_oneshot_maxflow_mincost(y_pred_batch, y_true_batch, opts, env):
    losses = []
    loss_vals = []
    loss_vals_normalized = []
    batch_size = y_pred_batch.shape[0]
    
    maxflow_weight = env._props.obj_weights[0]
    mincost_weight = env._props.obj_weights[1]

    for i in range(batch_size):
        y_pred = y_pred_batch[[i]]
        y_true = y_true_batch[[i]]
        opt = opts[[i]].item()
        
        y_pred = y_pred + 0.1 #ELU

        x_t = torch.narrow(y_pred+1e-32, 1, 0, env.get_num_tunnels())
        z_t = torch.narrow(y_pred, 1, env.get_num_tunnels(), y_pred.size(1) - env.get_num_tunnels())

        capacities = env._capacities
        if env._props.capacity_changes:
            x_t = x_t.multiply(torch.as_tensor(env._paths_health, device=env._device).unsqueeze(0))
            capacities = np.where(env._edges_health == 0, 1e-16, env._capacities * env._edges_health)
            z_t = z_t.multiply(torch.as_tensor(env._edges_health, device=env._device).unsqueeze(0))

        capacities_t = torch.as_tensor(capacities, device=env._device).unsqueeze(1)
        costs_t = torch.as_tensor(env._costs, device=env._device).unsqueeze(1)

        edges_weight = env._paths_to_edges.transpose(0,1).matmul(torch.transpose(x_t, 0, 1))
        edges_weight = torch.add(edges_weight, z_t.transpose(0,1))
        alpha = torch.max(edges_weight.divide(capacities_t))
        max_flow_on_tunnel = x_t / alpha
        max_flow_per_commodity = env._commodities_to_paths.matmul(max_flow_on_tunnel.transpose(0,1))
        actual_flow_per_commodity = torch.minimum(max_flow_per_commodity.transpose(0,1), y_true)
        max_mcf = torch.sum(actual_flow_per_commodity)
        
        #Min Cost
        paths_weight = torch.transpose(x_t+1e-16, 0, 1)
        commodity_total_weight = env._commodities_to_paths.matmul(paths_weight)
        #commodity_total_weight = torch.where(commodity_total_weight == 0, torch.tensor(1.0, dtype=y_pred.dtype), commodity_total_weight)
        paths_over_total = env._commodities_to_paths.transpose(0,1).matmul(1.0 / commodity_total_weight)
        paths_split = paths_weight.mul(paths_over_total)
        tmp_demand_on_paths = env._commodities_to_paths.transpose(0,1).matmul(actual_flow_per_commodity.transpose(0,1))
        demand_on_paths = tmp_demand_on_paths.mul(paths_split)
        flow_on_edges = env._paths_to_edges.transpose(0,1).matmul(demand_on_paths) - capacities_t
        
        cost_per_edge = flow_on_edges.multiply(costs_t)
        min_cost_loss = -torch.sum(cost_per_edge)
        min_cost_loss_val = torch.sum(capacities_t.multiply(costs_t)).item() - min_cost_loss.item()
        
        if env._props.so_mode == SOMode.TEST:
            congestion = flow_on_edges.divide(capacities_t)
            max_cong = torch.max(congestion)
            mlu_loss_val = max_cong.item()
            
            #cost inflation
            paths_cost = env._paths_to_edges.matmul(costs_t)
            weighted_costs = paths_split.multiply(paths_cost)
            sum_weighted_costs = env._commodities_to_paths.matmul(weighted_costs)
            cost_inflation_per_commodity = torch.where(env._commodity_min_path_cost > 0, sum_weighted_costs.divide(env._commodity_min_path_cost), 1e6)
            cost_inflation = torch.mean(cost_inflation_per_commodity[actual_flow_per_commodity.transpose(0,1) > 0])
            cost_inflation_weighted = torch.sum(cost_inflation_per_commodity.multiply(actual_flow_per_commodity.transpose(0,1))) / torch.sum(actual_flow_per_commodity)

            #Sending all demands
            tmp_demand_on_paths = env._commodities_to_paths.transpose(0,1).matmul(y_true.transpose(0,1))
            demand_on_paths = tmp_demand_on_paths.mul(paths_split)
            flow_on_edges = env._paths_to_edges.transpose(0,1).matmul(demand_on_paths)
            costs = flow_on_edges.multiply(costs_t)
            total_cost = torch.sum(costs)
            all_demands_min_cost_loss_val = total_cost.item()
            
            congestion = flow_on_edges.divide(capacities_t)
            max_cong = torch.max(congestion)
            all_demands_mlu_loss_val = max_cong.item()

            all_demands_cost_inflation = torch.mean(cost_inflation_per_commodity[y_true.transpose(0,1) > 0])
            all_demands_cost_inflation_weighted = torch.sum(cost_inflation_per_commodity.multiply(y_true.transpose(0,1))) / torch.sum(y_true)

        loss = -maxflow_weight*max_mcf - mincost_weight*min_cost_loss
        loss_val = -loss.item()
        if env._props.so_mode == SOMode.TEST:
            loss_val_normalized = np.array([1.0 if opt == 0.0 else max_mcf.item()/opt, max_mcf.item(), 
                                            min_cost_loss_val, loss_val, mlu_loss_val, all_demands_min_cost_loss_val, all_demands_mlu_loss_val, 
                                            cost_inflation.item(), cost_inflation_weighted.item(),all_demands_cost_inflation.item(), all_demands_cost_inflation_weighted.item()])
        else:
            loss_val_normalized = np.array([1.0 if opt == 0.0 else max_mcf.item()/opt, max_mcf.item(), min_cost_loss_val, loss_val])
        
        losses.append(loss)
        loss_vals.append(loss_val)
        loss_vals_normalized.append(loss_val_normalized)

    ret = sum(losses) / len(losses)
    if ret.item() != 0: ret = torch.sign(ret) * ret / ret.item()
    ret_val = sum(loss_vals) / len(loss_vals)
    ret_val_normalized = np.sum(loss_vals_normalized, axis=0) / len(loss_vals_normalized)
    
    return ret, ret_val, ret_val_normalized

def loss_fn_oneshot_maxflow_maxutil(y_pred_batch, y_true_batch, opts, env):
    losses = []
    loss_vals = []
    loss_vals_normalized = []
    batch_size = y_pred_batch.shape[0]
    
    maxflow_weight = env._props.obj_weights[0]
    maxutil_weight = env._props.obj_weights[1]

    for i in range(batch_size):
        y_pred = y_pred_batch[[i]]
        y_true = y_true_batch[[i]]
        opt = opts[[i]].item()
        
        y_pred = y_pred + 0.1 #ELU

        x_t = torch.narrow(y_pred+1e-32, 1, 0, env.get_num_tunnels())
        z_t = torch.narrow(y_pred, 1, env.get_num_tunnels(), y_pred.size(1) - env.get_num_tunnels())

        capacities = env._capacities
        if env._props.capacity_changes:
            x_t = x_t.multiply(torch.as_tensor(env._paths_health, device=env._device).unsqueeze(0))
            capacities = np.where(env._edges_health == 0, 1e-16, env._capacities * env._edges_health)
            z_t = z_t.multiply(torch.as_tensor(env._edges_health, device=env._device).unsqueeze(0))

        capacities_t = torch.as_tensor(capacities, device=env._device).unsqueeze(1)
        #costs_t = torch.as_tensor(env._costs, device=env._device).unsqueeze(1)

        edges_weight = env._paths_to_edges.transpose(0,1).matmul(torch.transpose(x_t, 0, 1))
        edges_weight = torch.add(edges_weight, z_t.transpose(0,1))
        alpha = torch.max(edges_weight.divide(capacities_t))
        max_flow_on_tunnel = x_t / alpha
        max_flow_per_commodity = env._commodities_to_paths.matmul(max_flow_on_tunnel.transpose(0,1))
        actual_flow_per_commodity = torch.minimum(max_flow_per_commodity.transpose(0,1), y_true)
        max_mcf = torch.sum(actual_flow_per_commodity)
        
        #MLU
        paths_weight = torch.transpose(x_t+1e-16, 0, 1)
        commodity_total_weight = env._commodities_to_paths.matmul(paths_weight)
        paths_over_total = env._commodities_to_paths.transpose(0,1).matmul(1.0 / commodity_total_weight)
        paths_split = paths_weight.mul(paths_over_total)
        tmp_demand_on_paths = env._commodities_to_paths.transpose(0,1).matmul(actual_flow_per_commodity.transpose(0,1))
        demand_on_paths = tmp_demand_on_paths.mul(paths_split)
        flow_on_edges = env._paths_to_edges.transpose(0,1).matmul(demand_on_paths)
        congestion = flow_on_edges.divide(capacities_t)
        max_cong = 1.0-torch.max(congestion)
        mlu_loss_val = 1.0-max_cong.item()

        loss = -maxflow_weight*max_mcf - maxutil_weight*max_cong
        loss_val = -loss.item()
        loss_val_normalized = np.array([1.0 if opt == 0.0 else max_mcf.item()/opt, max_mcf.item(), mlu_loss_val, -loss.item()])
        
        losses.append(loss)
        loss_vals.append(loss_val)
        loss_vals_normalized.append(loss_val_normalized)

    ret = sum(losses) / len(losses)
    #if ret.item() != 0: ret = torch.sign(ret) * ret / ret.item()
    ret_val = sum(loss_vals) / len(loss_vals)
    ret_val_normalized = np.sum(loss_vals_normalized, axis=0) / len(loss_vals_normalized)
    
    return ret, ret_val, ret_val_normalized

def loss_fn_oneshot_maxflow_mincost_maxutil(y_pred_batch, y_true_batch, opts, env):
    losses = []
    loss_vals = []
    loss_vals_normalized = []
    batch_size = y_pred_batch.shape[0]
    
    maxflow_weight = env._props.obj_weights[0]
    mincost_weight = env._props.obj_weights[1]
    maxutil_weight = env._props.obj_weights[2]

    for i in range(batch_size):
        y_pred = y_pred_batch[[i]]
        y_true = y_true_batch[[i]]
        opt = opts[[i]].item()
        
        y_pred = y_pred + 0.1 #ELU

        x_t = torch.narrow(y_pred+1e-32, 1, 0, env.get_num_tunnels())
        z_t = torch.narrow(y_pred, 1, env.get_num_tunnels(), y_pred.size(1) - env.get_num_tunnels())

        capacities = env._capacities
        if env._props.capacity_changes:
            x_t = x_t.multiply(torch.as_tensor(env._paths_health, device=env._device).unsqueeze(0))
            capacities = np.where(env._edges_health == 0, 1e-16, env._capacities * env._edges_health)
            z_t = z_t.multiply(torch.as_tensor(env._edges_health, device=env._device).unsqueeze(0))

        capacities_t = torch.as_tensor(capacities, device=env._device).unsqueeze(1)
        costs_t = torch.as_tensor(env._costs, device=env._device).unsqueeze(1)

        edges_weight = env._paths_to_edges.transpose(0,1).matmul(torch.transpose(x_t, 0, 1))
        edges_weight = torch.add(edges_weight, z_t.transpose(0,1))
        alpha = torch.max(edges_weight.divide(capacities_t))
        max_flow_on_tunnel = x_t / alpha
        max_flow_per_commodity = env._commodities_to_paths.matmul(max_flow_on_tunnel.transpose(0,1))
        actual_flow_per_commodity = torch.minimum(max_flow_per_commodity.transpose(0,1), y_true)
        max_mcf = torch.sum(actual_flow_per_commodity)
        
        #Cost and MLU
        paths_weight = torch.transpose(x_t+1e-16, 0, 1)
        commodity_total_weight = env._commodities_to_paths.matmul(paths_weight)
        paths_over_total = env._commodities_to_paths.transpose(0,1).matmul(1.0 / commodity_total_weight)
        paths_split = paths_weight.mul(paths_over_total)
        tmp_demand_on_paths = env._commodities_to_paths.transpose(0,1).matmul(actual_flow_per_commodity.transpose(0,1))
        demand_on_paths = tmp_demand_on_paths.mul(paths_split)
        flow_on_edges = env._paths_to_edges.transpose(0,1).matmul(demand_on_paths)
        
        cost_per_edge = flow_on_edges.multiply(costs_t)
        min_cost_loss = -torch.sum(cost_per_edge)
        min_cost_loss_val = -min_cost_loss.item()

        congestion = flow_on_edges.divide(capacities_t)
        max_cong = -torch.max(congestion)
        mlu_loss_val = -max_cong.item()

        loss = -maxflow_weight*max_mcf - mincost_weight*min_cost_loss - maxutil_weight*max_cong
        loss_val = -loss.item()
        loss_val_normalized = np.array([1.0 if opt == 0.0 else max_mcf.item()/opt, max_mcf.item(), min_cost_loss_val, mlu_loss_val, -loss.item()])
        
        losses.append(loss)
        loss_vals.append(loss_val)
        loss_vals_normalized.append(loss_val_normalized)

    ret = sum(losses) / len(losses)
    #if ret.item() != 0: ret = torch.sign(ret) * ret / ret.item()
    ret_val = sum(loss_vals) / len(loss_vals)
    ret_val_normalized = np.sum(loss_vals_normalized, axis=0) / len(loss_vals_normalized)
    
    return ret, ret_val, ret_val_normalized

def loss_fn_oneshot_maxflow_maxconc(y_pred_batch, y_true_batch, opts, env):
    
    maxflow_weight = env._props.obj_weights[0]
    maxconc_weight = env._props.obj_weights[1]
    capacities_t = torch.as_tensor(env._capacities, device=env._device) 

    y_pred_batch = y_pred_batch + 0.1 #ELU
    edges_weight = env._paths_to_edges.transpose(0,1).matmul(torch.transpose(y_pred_batch, 0, 1))
    alpha_e = edges_weight / capacities_t[:, None]
    alpha = alpha_e.max(dim=0).values
    max_flow_on_tunnel = y_pred_batch / alpha[:, None]
    actual_flow_per_commodity = env._commodities_to_paths.matmul(max_flow_on_tunnel.transpose(0,1)).transpose(0,1)
    max_mcf = torch.minimum(actual_flow_per_commodity, y_true_batch).sum(dim=1)
    
    max_concurrent_vec = torch.where(y_true_batch != 0, actual_flow_per_commodity / (y_true_batch+1e-16), torch.ones_like(y_true_batch))
    max_concurrent = max_concurrent_vec.min(dim=1).values
    
    loss = -maxflow_weight*max_mcf -maxconc_weight*max_concurrent
    
    ret = loss.mean()
    ret_val = ret.item()
    ret_val_normalized = np.array([torch.where(opts == 0, torch.tensor(1.0, device=env._device), max_mcf / opts).mean().item(), 
                                    max_mcf.mean().item(), max_concurrent.mean().item(), -ret.item()])
    
    return ret, ret_val, ret_val_normalized
