from core.consts import SOMode
from core.neural_networks import NeuralNetworkMaxUtil, NeuralNetworkMaxFlowMaxConc, NeuralNetworkMultiObjMultiInput
from core.loss_functions import maxflow_maxconc, maxutil, oneshot, maxflow_maxutil_seq

def get_model_config(props, env):
    batch_size = props.so_batch_size
    n_epochs = props.so_epochs
    output_dim = env.get_num_tunnels()

    if props.opt_function == "MAXUTIL":
        NeuralNetwork = NeuralNetworkMaxUtil
        loss_fn = maxutil.loss_fn_maxutil
    elif props.opt_function == "MAXFLOW_MAXUTIL_SEQ":
        NeuralNetwork = NeuralNetworkMaxUtil
        loss_fn = maxflow_maxutil_seq.loss_fn_maxflow_maxutil_seq
    elif props.opt_function == "MAXFLOW":
        NeuralNetwork = NeuralNetworkMaxFlowMaxConc
        loss_fn = maxflow_maxconc.loss_fn_maxflow_maxconc
    elif props.opt_function == "MAXCONC":
        if batch_size == 1:
            batch_size = props.so_max_conc_batch_size
            n_epochs = n_epochs*batch_size
        NeuralNetwork = NeuralNetworkMaxFlowMaxConc
        loss_fn = maxflow_maxconc.loss_fn_maxflow_maxconc
        if props.so_mode == SOMode.TEST:
            env._concurrent_flow_cdf = [0] * env.get_num_commodities()
    elif props.opt_function == "APPROX_MINCOST":
        NeuralNetwork = NeuralNetworkMaxFlowMaxConc
        loss_fn = oneshot.loss_fn_oneshot_maxflow_mincost_approx
    elif props.opt_function == "ONESHOT_MAXFLOW_MINCOST":
        if props.pareto_curve or props.capacity_changes:
            NeuralNetwork = NeuralNetworkMultiObjMultiInput
        else:
            NeuralNetwork = NeuralNetworkMaxFlowMaxConc
        loss_fn = oneshot.loss_fn_oneshot_maxflow_mincost
        output_dim += env.get_num_edges()
    elif props.opt_function == "ONESHOT_MAXFLOW_MAXUTIL":
        if props.pareto_curve or props.capacity_changes:
            NeuralNetwork = NeuralNetworkMultiObjMultiInput
        else:
            NeuralNetwork = NeuralNetworkMaxFlowMaxConc
        loss_fn = oneshot.loss_fn_oneshot_maxflow_maxutil
        output_dim += env.get_num_edges()
    elif props.opt_function == "ONESHOT_MAXFLOW_MINCOST_MAXUTIL":
        if props.pareto_curve or props.capacity_changes:
            NeuralNetwork = NeuralNetworkMultiObjMultiInput
        else:
            NeuralNetwork = NeuralNetworkMaxFlowMaxConc
        loss_fn = oneshot.loss_fn_oneshot_maxflow_mincost_maxutil
        output_dim += env.get_num_edges()
    elif props.opt_function == "ONESHOT_MAXFLOW_MAXCONC":
        if props.pareto_curve or props.capacity_changes:
            NeuralNetwork = NeuralNetworkMultiObjMultiInput
        else:
            NeuralNetwork = NeuralNetworkMaxFlowMaxConc
        loss_fn = oneshot.loss_fn_oneshot_maxflow_maxconc
    else:
        print("Unsupported optimization function.")
        exit(0)

    #Link failures
    input_dim_ext = []
    if props.capacity_changes:
        if props.failures_health_input == 'edges':
            input_dim_ext.append(env.get_num_edges())
        elif props.failures_health_input == 'paths':
            input_dim_ext.append(env.get_num_tunnels())
        else:
            assert props.failures_health_input == 'none'
    
    if props.pareto_curve:
        input_dim_ext.append(2 if props.opt_function == "ONESHOT_MAXFLOW_MINCOST_MAXUTIL" else 1)

    config = {
        'output_dim': output_dim,
        'input_dim_ext': input_dim_ext,
        'neural_network': NeuralNetwork,
        'loss_fn': loss_fn,
        'batch_size': batch_size,
        'n_epochs': n_epochs
    }

    env._config = config

    return config
