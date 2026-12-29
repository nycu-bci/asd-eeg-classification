import pickle
from xml.parsers.expat import model
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import argparse
import os
import time
from captum.attr import Saliency, NoiseTunnel, IntegratedGradients
import scipy.io as sio

from utils.config import load_config, get_model_path
from utils.variable import load_data_variables, get_stddev
from utils.load_save import load_preprocessed, load_data, save_values_gradient
from utils.models_list import choose_model
# from utils.saveData import save_values_shap, save_values_gradient
from utils.mask_utils import pgd, evaluate_an_epoch


os.environ["CUDA_VISIBLE_DEVICES"] = "0" #! use "0" for GPU 0, "1" for GPU 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

### ========== Argument Parser ==================== ###
parser = argparse.ArgumentParser(description='Explainable AI Interpretation')
# parser.add_argument('--config', type=str, required=True, help='Path to dataset YAML config')
parser.add_argument('--xAI', type=str, default='pgd',help='Type of explainable AI method to use (default: shap)')
parser.add_argument('--preprocessed_dir', type=str, required=True, help='Save root for preprocessed data')
parser.add_argument('--weight_dir', type=str, default='./checkpoints_results', help='Save root for model weights')
parser.add_argument('--save_dir', type=str, default='./xai_results', help='Save root for xai results')
parser.add_argument('--model', type=str, help='Model to use for explanation: SCCNet, EEG_Conformer, EEG_CNN, Oh_CNN, SzHNN, DeepConvNet, EEGNet, ShallowConvNet, MBSzEEGNet ')
parser.add_argument('--fold', type=int, default=0, help='Fold number which to explain (default: 0)')

argparses = parser.parse_args()
xAI = argparses.xAI
preprocessed_dir = argparses.preprocesse_dir
weight_dir = argparses.weight_dir
model_name = argparses.model
fold = argparses.fold

### ========== Argument Parser ==================== ###


### ========= Initialize parameters ===========###
# cfg = load_config(argparses.config)
# dataname = cfg['dataname']
# preprocessed_dir = cfg['preprocessed_dir']
SAVE_DIR = cfg['save_dir']
model_path = get_model_path(cfg, model_name, fold)
kfold = cfg.get('kfold', 5)
batch_size = cfg.get('batch_size', 32)
### ========= Initialize parameters ===========###

### ================================= Gradient ===================================== ###
class Gradient_exp():
    @staticmethod
    def get_saliency(model, data_loader_samples, data_loader_targets, bn=64, device=device): # Gradient
        start_time = time.time()
        print("Start Gradient explanation...")
        # 1) prepare DataLoader
        ds = TensorDataset(data_loader_samples, data_loader_targets.long())
        dl = DataLoader(ds, batch_size=bn, shuffle=False, drop_last=False)

        # 2) get saliency
        if model_name == 'SzHNN':
            model.train()
        else:
            model.eval()
        model.to(device)
        expls = None
        y_list = []     # Additionally accumulate all labels
        saliency = Saliency(model)

        for x_batch, y_batch in dl:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            x_batch.requires_grad_(True)
            model.zero_grad()
            
            if expls is None:
                feat_shape = tuple(x_batch.shape[1:])     # get batch dimensions from 1
                expls = np.zeros((0,) + feat_shape, dtype=np.float32)
            
            
            expl = saliency.attribute(x_batch, target=y_batch, abs=False)
            expls = np.concatenate((expls, expl.detach().cpu().numpy()))
            y_list.append(y_batch.detach().cpu().numpy())
            # print("Explained shape in loop:", expls.shape)
        
        grad = expls.squeeze().astype(np.float32)  # Remove unnecessary dimensions
        y_all = np.concatenate(y_list, axis=0).astype(np.int64) # make sure the labels is integer
        # print("Explained shape in function:", grad.shape)
        # print("Final y_all shape:", y_all.shape)
        # print("y_all length:", len(y_all))


        elapsed = time.time() - start_time
        print(f"Total {xAI} explanation time: {elapsed:.2f} seconds")

        return grad, y_all, len(y_all)
    

    @staticmethod
    def get_saliency_var(model, data_loader_samples, data_loader_targets, nt_type, bn=64, nt_samp=16, stdevs=1e-2, device=device): # Gradient Variations
        start_time = time.time()
        print(f"Start {nt_type} explanation...")

        # prepare DataLoader
        ds = TensorDataset(data_loader_samples, data_loader_targets.long())
        dl = DataLoader(ds, batch_size=bn, shuffle=False, drop_last=False)
        
        # get saliency
        if model_name == 'SzHNN' and xAI not in {'shap'}:
            model.train()
        else:
            model.eval()
        model.to(device)   
        expls = None
        y_list = []     # Additionally accumulate all labels
        saliency = Saliency(model)
        saliency_sg = NoiseTunnel(saliency)

        for i, (x_batch, y_batch) in enumerate(dl):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            model.zero_grad(set_to_none=True)

            if expls is None:
                feat_shape = tuple(x_batch.shape[1:])     # get batch dimensions from 1
                expls = np.zeros((0,) + feat_shape, dtype=np.float32)
            
            x_batch.requires_grad_(True)
            
            expl = saliency_sg.attribute(x_batch, target = y_batch,  abs = False, nt_type=nt_type, nt_samples=nt_samp,
                                        nt_samples_batch_size = bn, stdevs = stdevs)#[y_batch == output.argmax(dim=1)]
            expls = np.concatenate((expls, expl.detach().cpu().numpy()))
            y_list.append(y_batch.detach().cpu().numpy())
            # print("Explained shape in loop:", expls.shape)

        grad = expls.squeeze()  # Remove unnecessary dimensions
        y_all = np.concatenate(y_list, axis=0).astype(np.int64) # make sure the labels is integer
        # print("Explained shape in function:", grad.shape)
        # print("Final y_all shape:", y_all.shape)
        # print("y_all length:", len(y_all))


        elapsed = time.time() - start_time
        print(f"Total {xAI} explanation time: {elapsed:.2f} seconds")

        return grad, y_all, len(y_all)
    

    @staticmethod
    def get_integrated_gradients(model, data_loader_samples, data_loader_targets, bn=64, device=device): # Integrated Gradients
        start_time = time.time()
        print("Start Gradient explanation...")
        # prepare DataLoader
        ds = TensorDataset(data_loader_samples, data_loader_targets.long())
        dl = DataLoader(ds, batch_size=bn, shuffle=False, drop_last=False)
        
        # get saliency
        if model_name == 'SzHNN' and xAI not in {'shap'}:
            model.train()
        else:
            model.eval()
        model.to(device)
        expls = None
        y_list = []   # Additionally accumulate all labels
        ig = IntegratedGradients(model)

        for i, (x_batch, y_batch) in enumerate(dl):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            model.zero_grad(set_to_none=True)
            if expls is None:
                feat_shape = tuple(x_batch.shape[1:])     # get batch dimensions from 1
                expls = np.zeros((0,) + feat_shape, dtype=np.float32)
            x_batch.requires_grad_(True)
            
            expl = ig.attribute(x_batch, target = y_batch)
            expls = np.concatenate((expls, expl.detach().cpu().numpy()))
            y_list.append(y_batch.detach().cpu().numpy())
            # print("Explained shape in loop:", expls.shape)
        
        grad = expls.squeeze()
        y_all = np.concatenate(y_list, axis=0).astype(np.int64)
        # print("Explained shape in function:", grad.shape)
        # print("Final y_all shape:", y_all.shape)
        # print("y_all length:", len(y_all))


        elapsed = time.time() - start_time
        print(f"Total {xAI} explanation time: {elapsed:.2f} seconds")

        return grad, y_all, len(y_all)
### ================================= Gradient ===================================== ###

if __name__ == "__main__":
    ### =============== custom variable initializations =================== ###
    metadata, subjects, labels, labels_map = load_data_variables(dataname, metadata_path=cfg.get('metadata_path'))
    ch_names = cfg['ch_names']
    ch_num = len(ch_names)
    print(f"Dataset: {dataname}, Number of channels: {ch_num}")

    ### =============== custom variable initializations =================== ###


    ### =============== Load dataset =================== ###
    # Filter subjects and labels
    filtered_subjects, filtered_labels = [], []
    for sub, lab in zip(subjects, labels):
        if lab in labels_map:
            filtered_subjects.append(sub)
            filtered_labels.append(lab)

    label_dict = dict(zip(filtered_subjects, filtered_labels))
    #label_ids = [label_map[l] for l in filtered_labels]
    # Output for checking
    # print(f"Filtered {len(filtered_subjects)} subjects")
    # print(label_dict)

    print("Loading preprocessed data...")
    samples, targets, groups = load_preprocessed(preprocessed_dir, labels_map, label_dict)

    samples = torch.from_numpy(samples).float()   # one big tensor
    targets = torch.from_numpy(targets).float()    # one big tensor
    dataset = TensorDataset(samples, targets)

    fold_indices = load_data(samples, targets, groups, kfold)   # samples, targets, groups, kfold

    all_train_indices, all_val_indices, all_test_indices = fold_indices[fold]  # Get the indices for the specified fold (testing to run more faster)
    # all_train_indices, all_val_indices, all_test_indices = load_explainable_all_data(fold_indices)

    # choose the test data
    val_sample = samples[all_val_indices]
    test_sample = samples[all_test_indices]

    test_target = targets[all_test_indices]

    make_mat = False  #! whether to save the test data as .mat file for other usage
    
    if make_mat:
    # 設定儲存路徑
        mat_dir = f"datasets/masking/{dataname}"

        # 如果目錄不存在，建立目錄
        os.makedirs(mat_dir, exist_ok=True)

        # 建立完整的檔案路徑
        mat_filename = os.path.join(mat_dir, f"Cross_Subject_{model_name}_fold{fold}.mat")

        # 將 torch tensor 轉換為 numpy array（如果還是 tensor 的話）
        xtest = test_sample.cpu().numpy() if isinstance(test_sample, torch.Tensor) else test_sample
        ytest = test_target.cpu().numpy() if isinstance(test_target, torch.Tensor) else test_target

        # 儲存為 mat 檔案
        sio.savemat(mat_filename, {
            'xtest': xtest,
            'ytest': ytest
        })

        print(f"Data saved to {mat_filename}")
        print(f"xtest shape: {xtest.shape}")
        print(f"ytest shape: {ytest.shape}")

    ### =============== Load dataset =================== ###


    ### =============== Select model =================== ###
    models = choose_model(model_name, num_classes=2, num_channels=ch_num, time_points=samples.shape[2]) 
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    models.load_state_dict(checkpoint)

    # MSVTNet special wrapper for the forward function is tuple output (only need the first element)
    if model_name == 'MSVTNet':
            class _ModelWrapper(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, x):
                    out = self.m(x)
                    if isinstance(out, tuple):
                        return out[0]
                    return out
            
            models = _ModelWrapper(models)
            models.to(device)
            models.eval()
    ### =============== Select model =================== ###


    if xAI in ['gradient', 'grad_input']: # Gradient and Gradient * Input
        if model_name in ['SzHNN', 'Oh_CNN']:
            # For SzHNN and Oh_CNN, we do not need to unsqueeze the samples
            explained_samples = test_sample.to(device)
        else:
            explained_samples = test_sample.unsqueeze(1).to(device)

        explained_targets = test_target.to(device)
        print("Explained shape:", "Samples ", explained_samples.shape, "Targets", explained_targets.shape)


        grad, target_list, target_len = Gradient_exp.get_saliency(models, 
                                         explained_samples, 
                                         explained_targets, 
                                         batch_size, 
                                         device)
        print("Gradient finished. Shape:", grad.shape)

        if xAI == 'grad_input':
            grad = np.multiply(grad, test_sample)
            print("Gradient * Input finished. Shape:", grad.shape)

        # save gradient values
        save_values_gradient(SAVE_DIR, xAI, model_name, dataname, fold, grad, target_list, target_len)

    elif xAI == 'integrated_grad': # Integrated Gradients
        if model_name in ['SzHNN', 'Oh_CNN']:
            # For SzHNN and Oh_CNN, we do not need to unsqueeze the samples
            explained_samples = test_sample.to(device)
        else:
            explained_samples = test_sample.unsqueeze(1).to(device)
            
        explained_targets = test_target.to(device)

        grad, target_list, target_len = Gradient_exp.get_integrated_gradients(models,
                                                     explained_samples, 
                                                     explained_targets, 
                                                     batch_size, 
                                                     device)
        print(f"{xAI} finished. Shape:", grad.shape)

        # save values
        save_values_gradient(SAVE_DIR, xAI, model_name, dataname, fold, grad, target_list, target_len)

    elif xAI in ['smoothgrad', 'smoothgrad_sq', 'vargrad']:
        if model_name in ['SzHNN', 'Oh_CNN']:
            # For SzHNN and Oh_CNN, we do not need to unsqueeze the samples
            explained_samples = test_sample.to(device)
        else:
            explained_samples = test_sample.unsqueeze(1).to(device)

        print("Explained shape:", explained_samples.shape)
        
        stddev = get_stddev(explained_samples)  # Get average standard deviation for noise
        explained_targets = test_target.to(device)

        grad, target_list, target_len = Gradient_exp.get_saliency_var(models, 
                                             explained_samples, 
                                             explained_targets, 
                                             nt_type=xAI, 
                                             bn=batch_size, 
                                             stdevs=stddev, 
                                             device=device)
        print(f"{xAI} finished. Shape:", grad.shape)

        # save values
        save_values_gradient(SAVE_DIR, xAI, model_name, dataname, fold, grad, target_list, target_len)


    elif xAI == 'pgd':
        # ==== Adversarial Parameters ==== #
        loss_fn = nn.CrossEntropyLoss()

        if model_name in ['SzHNN', 'Oh_CNN']:
            explained_samples = test_sample.to(device)
        else:
            explained_samples = test_sample.unsqueeze(1).to(device)

        print("Explained shape:", explained_samples.shape)
        explained_targets = test_target.to(device)

        ds = TensorDataset(explained_samples, explained_targets.long())
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
        # ==== Adversarial Parameters ==== #

        # ==== Auto epsilon search: exponential probing + binary search ==== #
        num_classes = cfg.get('num_classes', 2)
        chance_level = 1.0 / num_classes
        tolerance = 0.01
        iter_steps = 20

        def run_pgd_and_eval(eps):
            """Run PGD with given epsilon and return (ae, acc)."""
            ae = pgd(models, device, dl, loss_fn, epsilon=eps, random_start=1e-8, iter_steps=iter_steps)
            x_adv = torch.Tensor(ae)
            advset = TensorDataset(x_adv, explained_targets.long())
            advloader = DataLoader(advset, batch_size=batch_size, shuffle=False)
            _, acc, _ = evaluate_an_epoch(models, device, advloader, loss_fn)
            return ae, acc

        # Phase 1: exponential probing to find epsilon range
        epsilon = 1e-4
        epsilon_max = 10.0
        best_ae, best_acc, best_eps = None, None, None
        print(f"PGD auto search: target acc = {chance_level:.2f} ± {tolerance}")

        while epsilon <= epsilon_max:
            ae, acc = run_pgd_and_eval(epsilon)
            print(f"  [probe] epsilon={epsilon:.6f} -> acc={acc:.4f}")
            if abs(acc - chance_level) <= tolerance:
                best_ae, best_acc, best_eps = ae, acc, epsilon
                break
            if acc <= chance_level:
                # found upper bound, go to binary search
                break
            epsilon *= 2
        else:
            # while loop ended without break — epsilon exceeded epsilon_max
            print(f"  [warning] epsilon exceeded {epsilon_max} without reaching chance level (last acc={acc:.4f})")

        # Phase 2: binary search if not yet within tolerance
        if best_ae is None and epsilon <= epsilon_max:
            eps_low = epsilon / 2
            eps_high = epsilon
            max_search = 15
            for i in range(max_search):
                mid = (eps_low + eps_high) / 2
                ae, acc = run_pgd_and_eval(mid)
                print(f"  [search {i+1}/{max_search}] epsilon={mid:.6f} -> acc={acc:.4f}")
                if abs(acc - chance_level) <= tolerance:
                    best_ae, best_acc, best_eps = ae, acc, mid
                    break
                if acc > chance_level:
                    eps_low = mid
                else:
                    eps_high = mid
            # if still not found, use the last result
            if best_ae is None:
                best_ae, best_acc, best_eps = ae, acc, mid
                print(f"  [warning] did not converge within tolerance, using acc={acc:.4f}")

        if epsilon > epsilon_max and best_ae is None:
            raise RuntimeError(f"PGD auto search failed: epsilon exceeded {epsilon_max} without reaching chance level")

        print(f"PGD auto search done: epsilon={best_eps:.6f}, acc={best_acc:.4f}")
        save_values_gradient(SAVE_DIR, xAI, model_name, dataname, fold, best_ae, test_target.numpy().astype(np.int64), len(test_target))
        print(f"Adversarial Evaluation -- Loss: N/A, ACC: {best_acc:.4f}")

    elif xAI == 'random':
        # Load existing gradient values to get shape and statistics
        gradient_path = os.path.join(SAVE_DIR, f'gradient/{model_name}/gradient_values_{dataname}_fold{fold}.pkl')
        
        if not os.path.exists(gradient_path):
            raise FileNotFoundError(f"Gradient file not found: {gradient_path}. Please run gradient first.")
        
        with open(gradient_path, "rb") as f:
            gradient_data = pickle.load(f)
        
        expl = gradient_data["grad"]
        target_list = gradient_data["y_all"]
        target_len = gradient_data["y_length"]

        # Generate random explanation with same shape and similar statistics
        random_expl = np.zeros(expl.shape, dtype=np.float32)
        for t in range(expl.shape[0]):
            random_expl[t] = np.random.normal(expl[t].mean(), expl[t].std(), expl[t].shape)
        grad = random_expl
        
        print(f"Random explanation generated. Shape: {grad.shape}")
        save_values_gradient(SAVE_DIR, xAI, model_name, dataname, fold, grad, target_list, target_len)
    else:
        raise ValueError(f"Unsupported xAI method: {xAI}.")
    
    