import sys
import os
import torch
from torch.utils.data import DataLoader
import numpy as np
import statistics
from tqdm import tqdm
import random
import math

sys.path.append(os.path.dirname(__file__))

import core.env
from core.env_args_parse import parse_args
from core.consts import SOMode
from core.dm_dataset import DmDataset
from core.utils import print_stats_to_file
from core.model_config import get_model_config
from core.failures import remove_edges, run_test

def train(props, env, config):
    # create the dataset
    train_dataset = DmDataset(props, env, False)
    # create a data loader for the train set
    train_dl = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    #create the model
    if props.continue_training_model is None:
        if len(config['input_dim_ext']) > 0:
            model = config['neural_network'](train_dataset.dm_input_size*props.hist_len, config['input_dim_ext'], config['output_dim'])
        else:    
            model = config['neural_network'](train_dataset.dm_input_size*props.hist_len, config['output_dim'])
        
        if props.double_precision: model.double()
        model = model.to(env._device)
    else:
        model = torch.load(props.continue_training_model, weights_only=False).to(env._device)
        model.train()
    env._primary_model = model
    
    # optimizer
    optimizer = torch.optim.Adam(model.parameters())

    if props.secondary_model_name:
        env._secondary_model = torch.load(props.secondary_model_name, weights_only=False).to(env._device)
        env._secondary_model.eval()
        model = env._secondary_model
    
    loss_fn = config['loss_fn']
    for epoch in range(config['n_epochs']):
        with tqdm(train_dl) as tepoch:
            loss_sum = None
            loss_count = 0
            for (inputs, targets, opts) in tepoch:
                if props.microbatch_size is None:
                    inputs = inputs.to(env._device)
                    targets = targets.to(env._device)
                    opts = opts.to(env._device)
                tepoch.set_description(f"Epoch {epoch}")
                inputs_ext = []
                if props.capacity_changes:
                    removed_edges = remove_edges(env)
                    if props.failures_health_input == 'edges':
                        inputs_ext_failures = torch.from_numpy(env._edges_health).unsqueeze(0).expand(inputs.shape[0], -1).to(env._device)
                    elif props.failures_health_input == 'paths':
                        inputs_ext_failures = torch.from_numpy(env._paths_health).unsqueeze(0).expand(inputs.shape[0], -1).to(env._device)
                    inputs_ext.append(inputs_ext_failures)
                if props.pareto_curve:
                    a = random.random()
                    props.obj_weights[0] = a
                    props.obj_weights[1] = 1.0 - a
                    inputs_ext_pareto = torch.full((inputs.shape[0], 1), a).to(env._device)
                    inputs_ext.append(inputs_ext_pareto)

                optimizer.zero_grad()
                if props.microbatch_size is not None:
                    loss_val, loss_val_normalized, n_samples = 0, None, inputs.shape[0]
                    tmp_loss_arr = []
                    num_micro_batches = math.ceil(n_samples / props.microbatch_size)
                    for mb_idx in range(num_micro_batches):
                        start = mb_idx * props.microbatch_size
                        end = min((mb_idx + 1) * props.microbatch_size, n_samples)
                        inputs_micro = inputs[start:end].to(env._device)
                        targets_micro = targets[start:end].to(env._device)
                        opts_micro = opts[start:end].to(env._device)
                        yhat = model(inputs_micro)
                        loss, tmp_loss_val, tmp_loss_val_normalized = loss_fn(yhat, targets_micro, opts_micro, env)
                        tmp_loss_val_normalized = np.atleast_1d(tmp_loss_val_normalized)
                        if loss_val_normalized is None: loss_val_normalized = np.zeros_like(tmp_loss_val_normalized)
                        loss_val += tmp_loss_val * inputs_micro.shape[0] / n_samples
                        loss_val_normalized += tmp_loss_val_normalized * inputs_micro.shape[0] / n_samples
                        loss = loss * inputs_micro.shape[0] / n_samples
                        loss.backward()
                else:
                    yhat = model(inputs) if len(config['input_dim_ext']) == 0 else model(inputs, inputs_ext)
                    loss, loss_val, loss_val_normalized = loss_fn(yhat, targets, opts, env)
                    loss.backward()
                
                optimizer.step()
                loss_val_normalized = np.atleast_1d(loss_val_normalized)
                if loss_sum is None: loss_sum = np.zeros_like(loss_val_normalized)
                loss_sum += loss_val_normalized
                loss_count += 1
                loss_avg = loss_sum / loss_count
                loss_str = "(" + ",".join(f"{v:.3f}" for v in loss_avg) + ")"
                tepoch.set_postfix(loss=loss_str)

        if props.save_checkpoints and (epoch + 1) % props.checkpoint_interval == 0:
            name, ext = os.path.splitext(props.model_name)
            torch.save(model, name + '_e' + str(epoch) + ext)
    
    #save the model
    torch.save(model, props.model_name)

def test(props, env, config):
    # create the dataset
    test_dataset = DmDataset(props, env, True)
    # create a data loader for the test set
    test_dl = DataLoader(test_dataset, batch_size=1, shuffle=False)
    #load the model
    model = torch.load(props.model_name, weights_only=False).to(env._device)
    model.eval()
    env._primary_model = model

    if props.secondary_model_name:
        env._secondary_model = torch.load(props.secondary_model_name, weights_only=False).to(env._device)
        env._secondary_model.eval()
        model = env._secondary_model

    non_fa_model = None
    if props.non_fa_model_name is not None:
        non_fa_model = torch.load(props.non_fa_model_name, weights_only=False)
        non_fa_model.eval()

    loss_fn = config['loss_fn']
    with torch.no_grad():
        with tqdm(test_dl) as tests:
            optimal_vals = []
            test_losses = []
            normalized_test_losses = []
            env._test_idx = 0
            for (inputs, targets, opts) in tests:
                inputs = inputs.to(env._device)
                targets = targets.to(env._device)
                opts = opts.to(env._device)
                if env._test_idx < props.test_start_idx or env._test_idx > props.test_end_idx:
                    env._test_idx += 1
                    continue
                inputs_ext = []
                if props.pareto_curve:
                    inputs_ext_pareto = torch.full((inputs.shape[0], 1), props.obj_weights[0]).to(env._device)
                    inputs_ext.append(inputs_ext_pareto)

                if not props.capacity_changes:
                    pred = model(inputs) if len(config['input_dim_ext']) == 0 else model(inputs, inputs_ext)
                    test_loss, test_loss_val, test_loss_val_normalized = loss_fn(pred, targets, opts, env)
                else:
                    test_loss, test_loss_val, test_loss_val_normalized = run_test(inputs, inputs_ext, targets, env, model, non_fa_model)
                test_losses.append(test_loss_val)
                test_loss_val_normalized = np.atleast_1d(test_loss_val_normalized)
                normalized_test_losses.append(test_loss_val_normalized)
                optimal_vals.append(opts[0].item())
                env._test_idx += 1
            
            avg_loss = statistics.mean(np.stack(normalized_test_losses,axis=0).T[0])
            print(f"Test Error: \n Avg loss: {avg_loss:>8f} \n")
            #print statistics to file
            with open(os.path.join(props.dataset_path, props.res_file_name), 'w') as f:
                rev = False if (props.opt_function == "MAXUTIL" or props.opt_function == "MLUMTCCOMB") else True
                print_stats_to_file(f, 'Optimal Values', optimal_vals, rev)
                print_stats_to_file(f, 'Actual Values', test_losses, rev)
                normalized_test_losses_lists = [list(t) for t in zip(*normalized_test_losses)]
                print_stats_to_file(f, 'Normalized Values', normalized_test_losses_lists[0], rev)
                for i in range(1, len(normalized_test_losses_lists)): #print additional values
                    print_stats_to_file(f, 'Additional Values ' + str(i), normalized_test_losses_lists[i], rev)

            with open(os.path.join(props.dataset_path, props.res_file_name.replace('.txt','.csv')), 'w') as f:
                assert len(normalized_test_losses_lists[1]) == len(normalized_test_losses_lists[2])
                f.write('OBJ1,OBJ2,Objective\n')
                for i in range(len(normalized_test_losses_lists[1])):
                    obj_val = props.obj_weights[0]*normalized_test_losses_lists[1][i] + props.obj_weights[1]*normalized_test_losses_lists[2][i]
                    f.write(repr(float(normalized_test_losses_lists[1][i])) + ',' + repr(float(normalized_test_losses_lists[2][i])) + ',' + repr(float(obj_val)) + '\n')
            
            if env._concurrent_flow_cdf is not None:
                env._concurrent_flow_cdf.sort()
                with open(os.path.join(props.dataset_path, 'concurrent_flow_cdf.txt'), 'w') as f:
                    for v in env._concurrent_flow_cdf:
                        f.write(str(v / len(test_losses)) + '\n')
def main():

    props = parse_args(sys.argv)
    env = core.env.Env(props)
    config = get_model_config(props, env)

    if props.so_mode == SOMode.TRAIN:
        train(props, env, config)

    elif props.so_mode == SOMode.TEST:
        test(props, env, config)

if __name__ == '__main__':
    main()
