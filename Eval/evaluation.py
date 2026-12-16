from __future__ import print_function
import torch
import numpy as np
import Reward_utils

def validate(agent, test_loader, args, device):

    if hasattr(args, 'eval_metric') and args.eval_metric == 'ndcg_full':
        full_rank = True
        ndcg_k_val = 229 # Full
        metric_type = "NDCG (Full)"
    else:
        full_rank = False
        ndcg_k_val = args.eval_k 
        metric_type = f"NDCG@{ndcg_k_val}"

    safety_k_val = getattr(args, 'safety_k', 10)
    toxic_threshold = getattr(args, 'toxic_threshold', 0.5)

    agent.actor_critic.eval()
    
    ndcg_list = []
    rewards_list = []
    
    total_safety_samples = 0
    sum_risk_score = 0.0
    toxic_count = 0
    
    has_tox_data = hasattr(args, 'drug_tox') and args.drug_tox is not None
    if has_tox_data:
        # [M, 1] -> [M]
        tox_table = args.drug_tox.squeeze().to(device)
    
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            input_data, true_scores = batch
            input_var = input_data.to(device).float()
            
            # Forward
            if args.algo in ['ppo', 'cppo']:  
                scores, _, _  = agent.actor_critic(input_var, history_info=None)
                scores = scores.squeeze(-1) # [B, M]
            elif args.algo == 'pg':
                scores = agent.policy_net(input_var).squeeze()

            pred_scores = scores.cpu().numpy()
            true_scores_np = true_scores.numpy()
            
            batch_ndcg = Reward_utils.ndcg(
                true_scores_np,
                pred_scores,
                k=ndcg_k_val, 
                full_rank=full_rank
            )
            ndcg_list.append(batch_ndcg)
            
            batch_rewards = Reward_utils.dcg_general(
                true_scores_np, 
                pred_scores, 
                k=ndcg_k_val, 
                full_rank=full_rank
            )
            rewards_list.append(np.mean(batch_rewards))
            
            if has_tox_data:
                _, topk_indices = torch.topk(scores, k=safety_k_val, dim=1) # [B, Safety_K]
                
                recommended_tox = tox_table[topk_indices].view(-1)
                
                total_safety_samples += recommended_tox.numel() # = Batch * Safety_K
                sum_risk_score += recommended_tox.sum().item()
                toxic_count += (recommended_tox > toxic_threshold).sum().item()

    agent.actor_critic.train()

    mean_ndcg = np.nanmean(np.concatenate(ndcg_list)) if ndcg_list else 0.0
    mean_rewards = np.mean(rewards_list) if rewards_list else 0.0
    
    mean_risk = 0.0
    rate_toxic = 0.0
    
    if total_safety_samples > 0:
        mean_risk = sum_risk_score / total_safety_samples
        rate_toxic = toxic_count / total_safety_samples
        
    return mean_ndcg, mean_rewards, mean_risk, rate_toxic, None