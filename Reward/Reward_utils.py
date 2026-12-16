import torch
import numpy as np
import torch.nn.functional as F

def compute_combined_reward(step, selected_drug_ids, end_masks, scores_t, true_scores, 
                            cell_histories, agent, device, drug_toxicity=None, remaining_drugs_list=None):
    
    active_mask = ~end_masks
    batch_size = selected_drug_ids.size(0)
    
    total_reward = torch.zeros(batch_size, 1, device=device)
    r_eff_tensor = torch.zeros(batch_size, 1, device=device)
    r_safe_tensor = torch.zeros(batch_size, 1, device=device)

    if not active_mask.any():
        return total_reward, r_eff_tensor, r_safe_tensor
    
    
    drug_efficacy = torch.gather(true_scores, 1, selected_drug_ids.unsqueeze(-1)).squeeze(-1)
    
    nan_mask = torch.isnan(drug_efficacy)
    drug_efficacy = torch.nan_to_num(drug_efficacy, 0.0)
    
    normalized_efficacy = drug_efficacy 
    numerator = torch.pow(2.0, normalized_efficacy) - 1.0
    denominator = torch.log2(torch.tensor(step + 2.0, device=device))
    r_eff_raw = numerator / denominator

    scale_factor = getattr(agent.args, 'reward_scale_factor', 10000.0) 
    r_eff = r_eff_raw / scale_factor

    
    # Safety
    r_safe = torch.zeros_like(r_eff)
    if drug_toxicity is not None:
        lambda_safety = getattr(agent.args, 'lambda_safety_reward', 1.0)
        current_tox = drug_toxicity[selected_drug_ids].squeeze(-1)
        r_safe = -1.0 * lambda_safety * (current_tox ** 2)
    
    total = r_eff + r_safe
    
    active_mask_float = active_mask.float().unsqueeze(-1) if active_mask.dim()==1 else active_mask.float()
    
    total_reward = total.unsqueeze(-1) * active_mask_float
    r_eff_tensor = r_eff.unsqueeze(-1) * active_mask_float
    r_safe_tensor = r_safe.unsqueeze(-1) * active_mask_float

    
    return total_reward, r_eff_tensor, r_safe_tensor

def dcg_general(true_scores, pre_scores, k, full_rank=False):
    B = true_scores.shape[0]
    dcg = np.zeros(B)
    for i in range(B):
        valid_mask = ~np.isnan(true_scores[i])
        if np.sum(valid_mask) == 0: continue
        rel = true_scores[i][valid_mask]
        pred = pre_scores[i][valid_mask]
        sort_indices = np.argsort(pred)[::-1]
        if full_rank: k_curr = len(rel)
        else: k_curr = min(k, len(rel))
        top_k_indices = sort_indices[:k_curr]
        
        numerator = 2**rel[top_k_indices] - 1
        denominator = np.log2(np.arange(2, k_curr + 2))
        dcg[i] = np.sum(numerator / denominator)
    return dcg

def ndcg(true_scores, pre_scores, k, full_rank=False):
    actual_dcg = dcg_general(true_scores, pre_scores, k, full_rank=full_rank)
    ideal_dcg = dcg_general(true_scores, true_scores, k, full_rank=full_rank)
    with np.errstate(divide='ignore', invalid='ignore'):
        ndcg_scores = actual_dcg / ideal_dcg
    ndcg_scores[ideal_dcg == 0] = 0.0
    ndcg_scores[np.isnan(ndcg_scores)] = 0.0
    return ndcg_scores