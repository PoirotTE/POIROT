import os
import glob
import numpy as np
from sklearn.linear_model import LinearRegression
from numpy.lib.stride_tricks import sliding_window_view
from subprocess import PIPE, Popen
import time
from tqdm import tqdm
import argparse


def compute_opt(param_file_name, args, idx):
    n_tries = 0
    poirot_lp = args.optimizer_file if args.optimizer_file is not None else os.path.join(os.path.dirname(__file__), '..', 'lib', 'poirot_lp.exe')
    while True: 
        process = Popen([poirot_lp] + [param_file_name], stdout=PIPE, stderr=PIPE)
        stdout, stderr = process.communicate()
        stdout = stdout.decode("utf-8")
        stderr = stderr.decode('utf-8')

        if stderr.strip() == "": break
        
        if 'optimze' in stderr.strip():
            print(stderr.strip())
            print("Error: Optimize: " + param_file_name)
            return
            
        nerr = 0
        for e in stderr.strip().split('\n'):
            if not e.startswith("WARNING:"): nerr += 1

        if nerr == 0: break #no error, only warnings
    
        print(stderr.strip())
        if n_tries >= 20: return
        n_tries += 1
        time.sleep(10)
        continue

    with open(os.path.join(os.path.dirname(param_file_name), str(idx) + '.opt'), 'w') as f:
        f.write(''.join(stdout.strip().split('\n')))

def write_dm_to_file(dm, f, n_nodes, args):
    positive_ind = np.where(dm > 0)[0]
    demands = []
    if len(positive_ind) == 0:
        print("Warning: Zero Matrix " + str(os.path.basename(f.name)))
        default_dst = '1' if args.num_regions is None else str(n_nodes - args.num_regions)
        demands.append('0 ' + default_dst + ' 0.0')
    else:
        for idx in positive_ind: demands.append(str(int(idx/n_nodes)) + ' ' + str(int(idx%n_nodes)) + ' ' + repr(args.scale_dms*float(dm[idx])))
    f.write(','.join(demands) + '\n')

def read_dms(dir_name):
    files = sorted(glob.glob(dir_name + "/*.hist"))
    print("Reading " + str(len(files)) + " files from " + dir_name)
    dms_list = []
    for f in files:
        dms_list.append(np.loadtxt(f))
    dms = np.concatenate(dms_list)
    return dms

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hist_len', type=int, default=1)
    parser.add_argument('--outdir', type=str, required=True)
    parser.add_argument('--topo', type=str, required=True)
    parser.add_argument('--type', type=str, choices=['prev', 'lr'], default='prev', help='prediction type')
    parser.add_argument('--obj_func', type=str, choices=['MAXUTIL', 'MAXFLOW', 'MAXCONC', 'MAXMINFAIR', 'MAXFLOW_MINCOST', 'MAXFLOW_MAXUTIL', 
                                                         'MAXFLOW_MAXCONC', 'MAXCONC_MAXFLOW', 'MAXFLOW_MINCOST_MAXUTIL', 'MAXFLOW_MAXUTIL_MINCOST', 
                                                         'ONESHOT_MAXFLOW_MAXCONC', 'ONESHOT_MAXFLOW_MINCOST', 'ONESHOT_MAXFLOW_MAXUTIL', 
                                                         'ONESHOT_MAXFLOW_MINCOST_MAXUTIL'], default='MAXUTIL', help='objective function')
    parser.add_argument('--obj_weights', type=str, nargs='+', default=['0.8', '0.2'])
    parser.add_argument('--tunnels_file', type=str, default='tunnels.txt', help='tunnels file name')
    parser.add_argument('--optimizer_file', type=str, help='path to poirot_lp')
    parser.add_argument('--num_regions', type=int)
    parser.add_argument('--scale_dms', type=float, default=1.0)
    parser.add_argument('--start_idx', type=int)
    parser.add_argument('--num_samples', type=int)
    args = parser.parse_args()

    topo_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'datasets', args.topo))
    if not os.path.exists(os.path.join(topo_path, args.outdir)): os.mkdir(os.path.join(topo_path, args.outdir))

    with open(os.path.join(topo_path, args.topo + '_int.txt')) as f:
        n_nodes = len(f.readlines())

    if args.type != 'prev':
        #read 'train' DMs
        train_dms = read_dms(os.path.join(topo_path, 'train'))
        assert train_dms.shape[1] == n_nodes * n_nodes

        #Train the model
        print("[+] Training the model")
        coeffs_dict = {}
        for i in tqdm(range(train_dms.shape[1])):
            X_train = sliding_window_view(train_dms[:,i][:-1], args.hist_len)
            y_train = train_dms[:,i][args.hist_len:]
            linear_reg = LinearRegression(n_jobs=-1, fit_intercept=False).fit(X_train, y_train)
            assert linear_reg.intercept_ == 0
            coeffs_dict[i] = linear_reg.coef_.copy()

        del train_dms

    #read 'test' DMs
    test_dms = read_dms(os.path.join(topo_path, 'test'))
    assert test_dms.shape[1] == n_nodes * n_nodes

    if args.type != 'prev':
        print("[+] Predicting demands")
        predicted = []
        for i in tqdm(range(test_dms.shape[1])):
            X_test = sliding_window_view(test_dms[:,i][:-1], args.hist_len)
            linear_reg = LinearRegression(n_jobs=-1, fit_intercept=False)
            linear_reg.coef_ = coeffs_dict[i]
            linear_reg.intercept_ = 0
            predicted.append(linear_reg.predict(X_test))
    
        y_pred = np.transpose(np.asarray(predicted)) #n_predictions x n_commodities
    else:
        y_pred = test_dms[:-args.hist_len]

    #generate param.tmp files and run POIROT_LP
    print("[+] Evaluating")
    for i in tqdm(range(y_pred.shape[0])):
        if args.start_idx is not None and i < args.start_idx: continue
        if args.start_idx is not None and args.num_samples is not None and i >= args.start_idx + args.num_samples: break
        param_file_name = os.path.join(topo_path, args.outdir, "param" + str(i) + ".tmp")
        with open(param_file_name, 'w') as f_param:
            f_param.write(args.obj_func)
            if args.obj_func.startswith('ONESHOT_'): f_param.write(' ' + ' '.join(args.obj_weights))
            f_param.write('\n')
            
            f_param.write(os.path.join(topo_path, args.topo + '_int.txt') + '\n')
            f_param.write(os.path.join(topo_path, args.tunnels_file) + '\n')        
            write_dm_to_file(y_pred[i], f_param, n_nodes, args)
            write_dm_to_file(test_dms[i+args.hist_len], f_param, n_nodes, args)
        #run POIROT_LP
        compute_opt(param_file_name, args, i)

if __name__ == '__main__':
    main()
