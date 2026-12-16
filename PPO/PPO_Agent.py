import torch
import torch.optim as optim
import torch.nn as nn
from models.Policy import PPO_Policy 
import torch.nn.functional as F
class PPO:
    def __init__(self, args, N, M, cell_dim, drug_embs, device, **kwargs):
        self.args = args
        self.device = device
        
        self.lr = args.lr
        self.eps = args.eps
        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm
        self.use_clipped_value_loss = True 

        drug_raw_dim = drug_embs.shape[1]

        self.actor_critic = PPO_Policy(
            N, M, cell_dim, drug_raw_dim, 
            drug_embs, args, device
        ).to(device)

        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=self.lr, eps=self.eps)

    def update(self, rollouts, scaler=None):

        
        # A. Efficacy Advantage
        advantages_eff = rollouts.returns_eff - rollouts.value_preds_eff
        advantages_eff = (advantages_eff - advantages_eff.mean()) / (advantages_eff.std() + 1e-5)
        
        # B. 安全优势 Safety Advantage
        advantages_safe = rollouts.returns_safe - rollouts.value_preds_safe
        advantages_safe = (advantages_safe - advantages_safe.mean()) / (advantages_safe.std() + 1e-5)

        value_loss_epoch = 0
        action_loss_epoch = 0
        dist_entropy_epoch = 0
        cl_loss_epoch = 0 
        total_loss_epoch = 0
        
        # ==============================================================
        # 2. PPO Update Loop
        # ==============================================================
        for e in range(self.ppo_epoch):
            data_generator = rollouts.feed_forward_generator(
                advantages_eff, advantages_safe, self.num_mini_batch
            )

            for sample in data_generator:
                (obs_batch, filter_masks, actions, old_log_probs, 
                 hist_drugs, hist_rews, 
                 val_preds_eff_batch, returns_eff_batch, adv_eff_batch, 
                 val_preds_safe_batch, returns_safe_batch, adv_safe_batch) = sample
                
                history_info = {
                    'drug_idxs': hist_drugs,   # [Batch, T_max]
                    'rewards': hist_rews       # [Batch, T_max]
                }

                # A. Evaluate Actions
                values_eff, values_safe, log_probs, dist_entropy, proj_feat1 = self.actor_critic.evaluate_actions(
                    obs_batch, filter_masks, actions, history_info=history_info
                )

                # B. Actor Loss
                ratio = torch.exp(log_probs - old_log_probs)
                
                beta = getattr(self.args, 'beta_safety', 0.5)
                combined_advantage = adv_eff_batch + beta * adv_safe_batch
                
                surr1 = ratio * combined_advantage
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * combined_advantage
                action_loss = -torch.min(surr1, surr2).mean()

                # C. Dual Critic Loss
                
                # 1. Critic Loss
                if self.use_clipped_value_loss:
                    v_pred_clipped = val_preds_eff_batch + (values_eff - val_preds_eff_batch).clamp(-self.clip_param, self.clip_param)
                    v_loss_eff_1 = (values_eff - returns_eff_batch).pow(2)
                    v_loss_eff_2 = (v_pred_clipped - returns_eff_batch).pow(2)
                    value_loss_eff = 0.5 * torch.max(v_loss_eff_1, v_loss_eff_2).mean()
                else:
                    value_loss_eff = 0.5 * (values_eff - returns_eff_batch).pow(2).mean()

                # 2. Critic Loss
                if self.use_clipped_value_loss:
                    v_pred_clipped_s = val_preds_safe_batch + (values_safe - val_preds_safe_batch).clamp(-self.clip_param, self.clip_param)
                    v_loss_safe_1 = (values_safe - returns_safe_batch).pow(2)
                    v_loss_safe_2 = (v_pred_clipped_s - returns_safe_batch).pow(2)
                    value_loss_safe = 0.5 * torch.max(v_loss_safe_1, v_loss_safe_2).mean()
                else:
                    value_loss_safe = 0.5 * (values_safe - returns_safe_batch).pow(2).mean()
                
                total_value_loss = value_loss_eff + value_loss_safe

                # D. Contrastive Loss) 
                cl_loss = torch.tensor(0.0, device=self.device)
                alpha_cl = getattr(self.args, 'alpha_contrastive', 0.0)
                
                if alpha_cl > 0:

                    CL_BATCH_SIZE = 64 
                    
                    current_batch_size = obs_batch.size(0)
                    if current_batch_size > CL_BATCH_SIZE:
                        indices = torch.randperm(current_batch_size, device=self.device)[:CL_BATCH_SIZE]
                        
                        obs_subset = obs_batch[indices]
                        hist_subset = {
                            'drug_idxs': history_info['drug_idxs'][indices],
                            'rewards': history_info['rewards'][indices]
                        }

                        z1_subset = proj_feat1[indices]
                    else:
                        obs_subset = obs_batch
                        hist_subset = history_info
                        z1_subset = proj_feat1

                    B_cl = obs_subset.size(0)
                    M = self.actor_critic.actor.M
                    
                    cell_expanded = obs_subset.unsqueeze(1).expand(B_cl, M, -1)
                    drug_indices = torch.arange(M, device=self.device).view(1, M, 1).expand(B_cl, M, 1).float()
                    full_input = torch.cat([cell_expanded, drug_indices], dim=-1)
                    
                    _, _, proj_feat2 = self.actor_critic.forward(full_input, hist_subset)
                    
                    # InfoNCE Loss 
                    z1 = F.normalize(z1_subset.reshape(-1, z1_subset.size(-1)), dim=1)
                    z2 = F.normalize(proj_feat2.reshape(-1, proj_feat2.size(-1)), dim=1)
                    
                    MAX_PAIRS = 2048
                    if z1.size(0) > MAX_PAIRS:
                        perm = torch.randperm(z1.size(0), device=self.device)[:MAX_PAIRS]
                        z1 = z1[perm]
                        z2 = z2[perm]
                    
                    temperature = getattr(self.args, 'temperature', 0.1)
                    logits = torch.matmul(z1, z2.T) / temperature
                    labels = torch.arange(z1.size(0), device=self.device)
                    
                    cl_loss = F.cross_entropy(logits, labels)

                loss = total_value_loss * self.value_loss_coef \
                     + action_loss \
                     - dist_entropy.mean() * self.entropy_coef \
                     + alpha_cl * cl_loss
                
                self.optimizer.zero_grad()
                
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                
                value_loss_epoch += total_value_loss.item()
                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.mean().item()
                if alpha_cl > 0:
                    cl_loss_epoch += cl_loss.item()
                total_loss_epoch += loss.item()

        num_updates = self.ppo_epoch * self.num_mini_batch
        return (value_loss_epoch / num_updates,
                action_loss_epoch / num_updates,
                dist_entropy_epoch / num_updates,
                cl_loss_epoch / num_updates, 
                total_loss_epoch / num_updates)

        
