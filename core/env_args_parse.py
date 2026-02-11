import os
import sys
from core.consts import OptConsts

def add_default_args(parser):
    
    # Environement arguments
    parser.add_argument("--opts_dir", type=str, default="opts")

    # Topology arguments
    parser.add_argument("--topo", type=str, default="TEST")
    parser.add_argument("--digraph", action="store_true")
    parser.add_argument('--num_regions', type=int) #nodes = [sending_nodes ; regions]
    parser.add_argument('--scale_dms', type=float, default=1.0)
    parser.add_argument('--scale_capacities', type=float, default=1.0)
    
    # Paths arguments
    parser.add_argument("--paths_from", type=str, default=OptConsts.PATHS_FROM_FILE)
    parser.add_argument("--num_tunnels", type=int, default=8)
    parser.add_argument("--paths_file", type=str, default="tunnels.txt")
    
    # POIROT arguments
    parser.add_argument('--so_mode', type=str, default="train")
    parser.add_argument("--so_epochs", type=int, default=1)
    parser.add_argument("--so_batch_size", type=int, default=1)
    parser.add_argument("--so_max_conc_batch_size", type=int, default=64)
    parser.add_argument('--hist_len', type=int, default=12)
    parser.add_argument("--use_current_dm", action="store_true")
    parser.add_argument("--opt_function", "--obj_func", type=str, default="MAXUTIL")
    parser.add_argument("--alpha_value", type=float, default=0.0) #For Alpha Fairness
    parser.add_argument("--num_traffic_classes", type=int, default=1)
    parser.add_argument("--model_name", type=str, default="model_poirot.pkl")
    parser.add_argument("--secondary_model_name", type=str)
    parser.add_argument("--continue_training_model", type=str)
    parser.add_argument("--save_checkpoints", action="store_true")
    parser.add_argument("--checkpoint_interval", type=int, default=1)
    parser.add_argument("--normalize_input", action="store_true")
    parser.add_argument('--scale_input', type=float, default=1e-9)
    parser.add_argument("--encode_input", type=str)
    parser.add_argument('--encoder_input_scale', type=float, default=1e-9)
    parser.add_argument("--double_precision", action="store_true")
    parser.add_argument("--microbatch_size", type=int)
    parser.add_argument('--obj_weights', type=float, nargs='+', default=[0.8, 0.2])
    parser.add_argument("--pareto_curve", action="store_true")
    parser.add_argument("--test_start_idx", type=int, default=0)
    parser.add_argument("--test_end_idx", type=int, default=sys.maxsize)
    parser.add_argument("--train_tms_dir", type=str, default='train')
    parser.add_argument("--test_tms_dir", type=str, default='test')
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--res_file_name", type=str, default='so_stats.txt')

    # Link Failures arguments
    parser.add_argument('--num_link_failures', type=int, default=0)
    parser.add_argument('--num_node_failures', type=int, default=0)
    parser.add_argument("--failures_input_dir", type=str, default="")
    parser.add_argument("--failures_out_dir_prefix", type=str, default="res_failures_")
    parser.add_argument("--failures_health_input", type=str, choices=['none', 'edges', 'paths'], default="none")
    parser.add_argument("--non_fa_model_name", type=str)
    parser.add_argument("--failure_scenarios_file_name", type=str)
    parser.add_argument("--failures_from_param_files", type=str)
    parser.add_argument("--run_oneshot_lp", action="store_true")
    parser.add_argument("--run_poirot_lp", action="store_true")
    parser.add_argument("--failures_rand_seed", type=int, default=12345)
    
    return parser


def process_args(prog, args):
    base_path = os.path.dirname(os.path.abspath(prog))
    
    args.base_path = base_path
    args.poirot_lp_loc = os.path.join(base_path , 'lib', 'poirot_lp.exe')

    dataset_path = os.path.join(base_path, 'datasets', args.topo)
    args.dataset_path = dataset_path
    graph_name = args.topo + '_int.pickle.nnet'
    args.graph_path = os.path.join(dataset_path, graph_name)
    
    args.capacity_changes = args.num_link_failures > 0 or args.num_node_failures > 0 \
        or args.failure_scenarios_file_name is not None or args.failures_from_param_files is not None

    return args

def parse_args(args):
    import argparse

    parser = argparse.ArgumentParser()
    parser = add_default_args(parser)
    args_ = parser.parse_args(args[1:])
    
    # add additional metadata
    args_ = process_args(args[0], args_)

    return args_
