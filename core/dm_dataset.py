import numpy as np
import torch
from torch.utils.data import Dataset
from core.utils import load_dms_from_files
from core.neural_networks import Autoencoder

class DmDataset(Dataset):
    def __init__(self, props=None, env=None, is_test=None):
        # store the inputs and outputs
        assert props is not None and env is not None and is_test is not None
        tms, opts = load_dms_from_files(props, env, is_test)

        n_commodities = env.get_num_commodities()
        
        self.dm_input_size = n_commodities
        input_data = tms
        
        if props.encode_input:
            autoencoder = torch.load(props.encode_input, weights_only=False).to(env._device)
            autoencoder.eval()
            latent_dim = list(autoencoder.encoder.children())[-1].out_features
            self.dm_input_size = latent_dim
            with torch.no_grad():
                dms_tensor = torch.from_numpy(tms.reshape(int(tms.shape[0]/n_commodities), n_commodities)).to(env._device)
                encoded_dms = autoencoder.encoder(dms_tensor * props.encoder_input_scale).cpu().numpy()
                encoded_dms = encoded_dms.reshape(-1)
            input_data = encoded_dms
        
        if props.use_current_dm:
            self.X = np.lib.stride_tricks.sliding_window_view(input_data, self.dm_input_size*props.hist_len)[::self.dm_input_size, :]
            self.y = np.lib.stride_tricks.sliding_window_view(tms, n_commodities)[n_commodities*(props.hist_len-1)::n_commodities, :]
            self.opts = opts[(props.hist_len-1):]
        else:
            self.X = np.lib.stride_tricks.sliding_window_view(input_data, self.dm_input_size*props.hist_len)[:-self.dm_input_size:self.dm_input_size, :]
            self.y = np.lib.stride_tricks.sliding_window_view(tms, n_commodities)[n_commodities*props.hist_len::n_commodities, :]
            self.opts = opts[props.hist_len:]
        
        self.dataset_len = len(self.X)

        input_min_vals = np.min(input_data.reshape(int(input_data.shape[0]/self.dm_input_size), self.dm_input_size), axis=0)
        input_max_vals = np.max(input_data.reshape(int(input_data.shape[0]/self.dm_input_size), self.dm_input_size), axis=0)
        self.min_vals = np.tile(input_min_vals, props.hist_len) if props.normalize_input else None
        self.norm_val = np.tile(np.where(input_max_vals > input_min_vals, input_max_vals - input_min_vals, 1.0), props.hist_len) if props.normalize_input else None
        self.input_scale_factor = props.scale_input
        
        env._dm_dataset = self
        self.all_dms = np.lib.stride_tricks.sliding_window_view(tms, n_commodities)[::n_commodities, :]

    # number of rows in the dataset
    def __len__(self):
        return self.dataset_len

    # get a row at an index
    def __getitem__(self, idx):
        if self.norm_val is not None:
            return [np.divide(self.X[idx].copy() - self.min_vals, self.norm_val), self.y[idx].copy(), self.opts[idx]]
        else:
            return [self.X[idx].copy() * self.input_scale_factor, self.y[idx].copy(), self.opts[idx]]
    
    def get_dm(self, idx):
        return self.all_dms[idx]
