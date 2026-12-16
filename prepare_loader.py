import os
import pickle
import torch
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset

def prepare_loader(args):

    fold_dir = os.path.join(args.data_root, f"fold_{args.fold}")
    print(f"Loading data from: {fold_dir}")

    feat_path = os.path.join(fold_dir, "features.pt")
    split_path = os.path.join(fold_dir, "split_info.pt")
    resp_path = os.path.join(fold_dir, "response_split_rl.pkl")

    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Feature file not found: {feat_path}")

    data_dict = torch.load(feat_path, map_location="cpu")
    cell_embs = data_dict["cell_features"]
    drug_embs = data_dict["drug_features"]
    drug_tox = data_dict.get("drug_toxicity", None)
    cell_ids_all = data_dict["cell_lines"]
    drug_ids_all = data_dict["drug_ids"]


    LIMIT_DRUGS = args.limit_drugs
    
    if LIMIT_DRUGS is not None and LIMIT_DRUGS < len(drug_ids_all):
        
        drug_ids_all = drug_ids_all[:LIMIT_DRUGS]
        drug_embs = drug_embs[:LIMIT_DRUGS]
        if drug_tox is not None:
            drug_tox = drug_tox[:LIMIT_DRUGS]

    split_info = torch.load(split_path)
    train_ids = split_info["train_ids"]
    test_ids = split_info["test_ids"]

    with open(resp_path, "rb") as f:
        resp_dict = pickle.load(f)
    
    full_resp = resp_dict["full"]


    full_resp = full_resp.reindex(columns=drug_ids_all)

    def build_dataset(target_cell_ids, response_df_full):
        indices = []
        valid_y = []
        id2idx = {cid: i for i, cid in enumerate(cell_ids_all)}
        
        for cid in target_cell_ids:
            if cid in id2idx and cid in response_df_full.index:
                indices.append(id2idx[cid])
                valid_y.append(response_df_full.loc[cid].values)
        
        if not indices: return None, None, None, 0

        N_sel = len(indices)
        M = len(drug_ids_all) 
        
        sel_cell_embs = cell_embs[indices] 
        cell_rep = sel_cell_embs.unsqueeze(1).repeat(1, M, 1)
        drug_inds = torch.arange(M).view(1, M, 1).repeat(N_sel, 1, 1).float()
        
        input_tensor = torch.cat([cell_rep, drug_inds], dim=2)
        y_tensor = torch.tensor(np.array(valid_y), dtype=torch.float32)
        
        dataset = TensorDataset(input_tensor, y_tensor)
        return dataset, input_tensor, y_tensor, N_sel

    train_dataset, train_input, train_Y, N_train = build_dataset(train_ids, full_resp)
    test_dataset, test_input, test_Y, N_test = build_dataset(test_ids, full_resp)
    
    overall_mean = None
    if train_Y is not None:
        overall_mean = torch.nanmean(train_Y).item()

    return (
        N_train, len(drug_ids_all), cell_embs.shape[1], 
        drug_embs, drug_tox,
        train_dataset, test_dataset, 
        train_input, test_input,
        train_Y, test_Y,
        overall_mean
    )