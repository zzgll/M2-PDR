import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
import numpy as np
import scipy
import torch.nn.functional as F
import sys
import os
from torch.nn.utils.rnn import pad_sequence
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Reward_utils import compute_combined_reward

class RolloutStorage():
    def __init__(self, num_steps, num_processes, obs_actor_shape, obs_critic_shape, M):
        self.num_steps = num_steps
        self.num_processes = num_processes
        self.obs_actor_shape = obs_actor_shape
        self.M = M 
        
        self.obs_actor = torch.zeros(num_steps*num_processes, obs_actor_shape, dtype=torch.float32)
        self.actions = torch.zeros(num_steps*num_processes, 1).long()
        self.action_log_probs = torch.zeros(num_steps*num_processes, 1, dtype=torch.float32)
        self.masks = torch.ones(num_steps*num_processes, 1, dtype=torch.float32)
        self.filter_masks = torch.zeros(num_steps*num_processes, M) 
        self.dist_entropys = torch.zeros(num_steps*num_processes, 1)
        
        # === Efficacy ===
        self.rewards_eff = torch.zeros(num_steps*num_processes, 1, dtype=torch.float32)
        self.value_preds_eff = torch.zeros(num_steps*num_processes, 1, dtype=torch.float32)
        self.returns_eff = torch.zeros(num_steps*num_processes, 1, dtype=torch.float32)
        
        # === Safety ===
        self.rewards_safe = torch.zeros(num_steps*num_processes, 1, dtype=torch.float32)
        self.value_preds_safe = torch.zeros(num_steps*num_processes, 1, dtype=torch.float32)
        self.returns_safe = torch.zeros(num_steps*num_processes, 1, dtype=torch.float32)
        
        # === History ===
        self.end_masks_ind = torch.zeros(num_processes)
        self.hist_drugs = torch.zeros(num_steps*num_processes, num_steps, dtype=torch.long)
        self.hist_rewards = torch.zeros(num_steps*num_processes, num_steps, dtype=torch.float32)
        
        self.steps = 0

    def to(self, device):
        self.obs_actor = self.obs_actor.to(device)
        self.actions = self.actions.to(device)
        self.action_log_probs = self.action_log_probs.to(device)
        self.masks = self.masks.to(device)
        self.filter_masks = self.filter_masks.to(device)
        self.dist_entropys = self.dist_entropys.to(device)
        self.hist_drugs = self.hist_drugs.to(device)
        self.hist_rewards = self.hist_rewards.to(device)
        
        self.rewards_eff = self.rewards_eff.to(device)
        self.value_preds_eff = self.value_preds_eff.to(device)
        self.returns_eff = self.returns_eff.to(device)
        
        self.rewards_safe = self.rewards_safe.to(device)
        self.value_preds_safe = self.value_preds_safe.to(device)
        self.returns_safe = self.returns_safe.to(device)

    def sample_num_steps(self, agent, input, scores, true_scores, critic_inputs, drug_toxicity=None):
        num_process = scores.size(0) 
        device = scores.device
        
        paths = [] 
        
        valid_counts = (~torch.isnan(true_scores)).sum(dim=1).long()
        max_steps_batch = valid_counts.max().item()
        
        filter_masks = torch.full_like(scores, float('-inf'), device=device)
        filter_masks[~torch.isnan(true_scores)] = 0.0
        
        batch_hist_drugs = torch.zeros(num_process, self.num_steps, dtype=torch.long, device=device)
        batch_hist_rews = torch.zeros(num_process, self.num_steps, dtype=torch.float32, device=device)
        
        buf_actions = torch.zeros(num_process, max_steps_batch, 1, dtype=torch.long, device=device)
        buf_log_pi = torch.zeros(num_process, max_steps_batch, 1, device=device)
        buf_entropy = torch.zeros(num_process, max_steps_batch, 1, device=device)
        buf_masks = torch.zeros(num_process, max_steps_batch, self.M, device=device)
        
        buf_rewards_eff = torch.zeros(num_process, max_steps_batch, 1, device=device)
        buf_values_eff = torch.zeros(num_process, max_steps_batch, 1, device=device)
        buf_rewards_safe = torch.zeros(num_process, max_steps_batch, 1, device=device)
        buf_values_safe = torch.zeros(num_process, max_steps_batch, 1, device=device)
        
        for step in range(max_steps_batch):
            active_mask = (valid_counts > step) 
            if not active_mask.any(): break
            active_indices = torch.where(active_mask)[0]
            
            curr_input = input[active_mask]
            current_step_mask = filter_masks[active_mask].clone() 
            
            curr_hist_info = {
                'drug_idxs': batch_hist_drugs[active_mask], 
                'rewards': batch_hist_rews[active_mask]
            }
            
            with torch.no_grad():
                scores_pred, state_rep, _ = agent.actor_critic.actor(curr_input, history_info=curr_hist_info)
                scores_pred = scores_pred.squeeze(-1) 
                
                selected_drug_ids, _ = agent.actor_critic.sample_action(
                    scores_pred, current_step_mask.unsqueeze(-1)) 
                selected_drug_ids = selected_drug_ids.squeeze()
                if selected_drug_ids.dim() == 0: selected_drug_ids = selected_drug_ids.unsqueeze(0)
                
                val_eff, val_safe = agent.actor_critic.get_values(state_rep)

            rew_total, rew_eff, rew_safe = compute_combined_reward(
                step=step,
                selected_drug_ids=selected_drug_ids,
                end_masks=torch.zeros(len(active_indices), dtype=torch.bool, device=device),
                scores_t=scores_pred,
                true_scores=true_scores[active_mask],
                cell_histories=None, 
                agent=agent,
                device=device,
                drug_toxicity=drug_toxicity 
            )
            
            batch_hist_drugs[active_indices, step] = selected_drug_ids
            batch_hist_rews[active_indices, step] = rew_total.squeeze()
            
            log_prob, dist_entropy = agent.actor_critic.get_log_prob(
                scores_pred, current_step_mask.unsqueeze(-1), selected_drug_ids.unsqueeze(-1)
            )

            filter_masks[active_indices] = filter_masks[active_indices].scatter(
                1, selected_drug_ids.unsqueeze(1), float('-inf')
            )

            buf_actions[active_indices, step, 0] = selected_drug_ids
            buf_log_pi[active_indices, step, 0] = log_prob.squeeze().float()
            buf_entropy[active_indices, step, 0] = dist_entropy.squeeze().float()
            buf_masks[active_indices, step] = current_step_mask.float()
            
            buf_rewards_eff[active_indices, step, 0] = rew_eff.squeeze().float()
            buf_values_eff[active_indices, step, 0] = val_eff.squeeze().float()
            
            buf_rewards_safe[active_indices, step, 0] = rew_safe.squeeze().float()
            buf_values_safe[active_indices, step, 0] = val_safe.squeeze().float()

        for i in range(num_process):
            L = valid_counts[i].item()
            if L == 0: continue
            
            self.end_masks_ind[i] = L
            
            if self.steps + L - 1 < self.masks.size(0):
                self.masks[self.steps + L - 1] = 0.0

            hist_d = torch.zeros(L, self.num_steps, dtype=torch.long, device=device)
            hist_r = torch.zeros(L, self.num_steps, dtype=torch.float32, device=device)
            for t in range(1, L):
                hist_d[t, :t] = batch_hist_drugs[i, :t]
                hist_r[t, :t] = batch_hist_rews[i, :t]

            path = {
                "actions": buf_actions[i, :L],
                "log_pi": buf_log_pi[i, :L],
                "dist_entropy": buf_entropy[i, :L],
                "obs_actor": input[i, 0, :-1].unsqueeze(0).repeat(L, 1),
                "hist_drugs": hist_d,
                "hist_rewards": hist_r,
                "filter_masks": buf_masks[i, :L],
                "rewards_eff": buf_rewards_eff[i, :L],
                "value_preds_eff": buf_values_eff[i, :L],
                "rewards_safe": buf_rewards_safe[i, :L],
                "value_preds_safe": buf_values_safe[i, :L]
            }
            paths.append(path)
            self.steps += L
            
        return paths

    def _flatten_and_cat(self, paths, key):
        device = self.obs_actor.device
        parts = []
        for path in paths:
            v = path[key]
            if isinstance(v, torch.Tensor):
                t = v.detach()
                
                if t.dim() == 0: 
                    t = t.view(1, 1)
                elif t.dim() == 1: 
                    t = t.view(-1, 1)
                
                parts.append(t.to(device))
                
        if len(parts) == 0: return torch.zeros(0, 1, device=device)
        return torch.cat(parts, dim=0)

    def sample_concatenate(self, paths):
        time_steps_this_batch = self.steps

        log_pi_n = self._flatten_and_cat(paths, "log_pi")
        ac_n = self._flatten_and_cat(paths, "actions").long()
        ob_actor_n = self._flatten_and_cat(paths, "obs_actor")
        dist_entropy_n = self._flatten_and_cat(paths, "dist_entropy")
        hist_drugs_n = self._flatten_and_cat(paths, "hist_drugs").long()
        hist_rews_n = self._flatten_and_cat(paths, "hist_rewards")
        filter_masks_n = self._flatten_and_cat(paths, "filter_masks")
        
        re_eff_n = self._flatten_and_cat(paths, "rewards_eff")
        val_eff_n = self._flatten_and_cat(paths, "value_preds_eff")
        
        re_safe_n = self._flatten_and_cat(paths, "rewards_safe")
        val_safe_n = self._flatten_and_cat(paths, "value_preds_safe")

        if time_steps_this_batch > 0:
            self.obs_actor[:time_steps_this_batch].copy_(ob_actor_n)
            self.action_log_probs[:time_steps_this_batch].copy_(log_pi_n)
            self.actions[:time_steps_this_batch].copy_(ac_n)
            self.dist_entropys[:time_steps_this_batch].copy_(dist_entropy_n)
            self.hist_drugs[:time_steps_this_batch].copy_(hist_drugs_n)
            self.hist_rewards[:time_steps_this_batch].copy_(hist_rews_n)
            self.filter_masks[:time_steps_this_batch].copy_(filter_masks_n)
            
            self.rewards_eff[:time_steps_this_batch].copy_(re_eff_n)
            self.value_preds_eff[:time_steps_this_batch].copy_(val_eff_n)
            self.rewards_safe[:time_steps_this_batch].copy_(re_safe_n)
            self.value_preds_safe[:time_steps_this_batch].copy_(val_safe_n)

        # Slice buffers
        self.obs_actor = self.obs_actor[:time_steps_this_batch].clone()
        self.action_log_probs = self.action_log_probs[:time_steps_this_batch].clone()
        self.actions = self.actions[:time_steps_this_batch].clone()
        self.filter_masks = self.filter_masks[:time_steps_this_batch].clone()
        self.dist_entropys = self.dist_entropys[:time_steps_this_batch].clone()
        self.hist_drugs = self.hist_drugs[:time_steps_this_batch].clone()
        self.hist_rewards = self.hist_rewards[:time_steps_this_batch].clone()
        
        self.rewards_eff = self.rewards_eff[:time_steps_this_batch].clone()
        self.value_preds_eff = self.value_preds_eff[:time_steps_this_batch].clone()
        self.returns_eff = self.returns_eff[:time_steps_this_batch].clone()
        
        self.rewards_safe = self.rewards_safe[:time_steps_this_batch].clone()
        self.value_preds_safe = self.value_preds_safe[:time_steps_this_batch].clone()
        self.returns_safe = self.returns_safe[:time_steps_this_batch].clone()

    def _compute_returns_generic(self, rewards, value_preds, returns_buffer, use_gae, gamma, gae_lambda):

        device = rewards.device
        
        lengths = self.end_masks_ind.long().cpu().tolist()
        
        if sum(lengths) != rewards.size(0):
            pass

        rewards_list = list(torch.split(rewards, lengths))
        values_list = list(torch.split(value_preds, lengths))
        
        padded_rewards = pad_sequence(rewards_list, batch_first=True, padding_value=0.0)
        padded_values = pad_sequence(values_list, batch_first=True, padding_value=0.0)
        
        B, T, _ = padded_rewards.size()
        gae = torch.zeros(B, 1, device=device)
        padded_returns = torch.zeros_like(padded_rewards)

        for t in reversed(range(T)):

            is_valid = (torch.tensor(lengths, device=device).unsqueeze(1) > t).float()
            
            if t == T - 1:
                next_val = torch.zeros(B, 1, device=device)
            else:
                next_val = padded_values[:, t+1, :]
                
            curr_val = padded_values[:, t, :]
            curr_rew = padded_rewards[:, t, :]
            
            if use_gae:
                delta = curr_rew + gamma * next_val - curr_val
                gae = delta + gamma * gae_lambda * gae

                gae = gae * is_valid

                padded_returns[:, t, :] = (gae + curr_val) * is_valid
            else:
                if t == T - 1:
                    ret = curr_rew
                else:
                    ret = curr_rew + gamma * padded_returns[:, t+1, :]
                padded_returns[:, t, :] = ret * is_valid

        flat_returns = torch.cat([padded_returns[i, :l] for i, l in enumerate(lengths)], dim=0)
        returns_buffer.copy_(flat_returns)

    def compute_returns(self, use_gae, gamma, gae_lambda, use_proper_time_limits=False):
        self._compute_returns_generic(self.rewards_eff, self.value_preds_eff, self.returns_eff, use_gae, gamma, gae_lambda)
        self._compute_returns_generic(self.rewards_safe, self.value_preds_safe, self.returns_safe, use_gae, gamma, gae_lambda)

    def feed_forward_generator(self, adv_eff, adv_safe, num_mini_batch=None):
        batch_size = self.steps if not hasattr(self.steps, "item") else self.steps.item()
        mini_batch_size = batch_size // num_mini_batch
        sampler = BatchSampler(SubsetRandomSampler(range(batch_size)), mini_batch_size, drop_last=True)
        
        for indices in sampler:
            obs_actor_batch = self.obs_actor.view(-1, self.obs_actor.size(1))[indices]
            filter_masks_batch = self.filter_masks.view(-1, self.filter_masks.size(1))[indices]
            actions_batch = self.actions.view(-1, 1)[indices]
            old_action_log_probs_batch = self.action_log_probs.view(-1, 1)[indices]
            hist_drugs_batch = self.hist_drugs[indices]
            hist_rewards_batch = self.hist_rewards[indices]
            
            val_preds_eff_batch = self.value_preds_eff.view(-1, 1)[indices]
            returns_eff_batch = self.returns_eff.view(-1, 1)[indices]
            adv_eff_batch = adv_eff.view(-1, 1)[indices]
            
            val_preds_safe_batch = self.value_preds_safe.view(-1, 1)[indices]
            returns_safe_batch = self.returns_safe.view(-1, 1)[indices]
            adv_safe_batch = adv_safe.view(-1, 1)[indices]

            yield obs_actor_batch, filter_masks_batch, actions_batch, old_action_log_probs_batch, \
                  hist_drugs_batch, hist_rewards_batch, \
                  val_preds_eff_batch, returns_eff_batch, adv_eff_batch, \
                  val_preds_safe_batch, returns_safe_batch, adv_safe_batch

    def after_update(self):
        num_steps = self.num_steps
        num_processes = self.num_processes
        
        self.obs_actor = torch.zeros(num_steps*num_processes, self.obs_actor_shape)
        self.action_log_probs = torch.zeros(num_steps*num_processes, 1)
        self.actions = torch.zeros(num_steps*num_processes, 1).long()
        self.masks = torch.ones(num_steps*num_processes, 1)
        self.filter_masks = torch.zeros(num_steps*num_processes, self.M) 
        self.end_masks_ind = torch.zeros(num_processes)
        self.dist_entropys = torch.zeros(num_steps*num_processes, 1)
        self.hist_drugs = torch.zeros(num_steps*num_processes, num_steps, dtype=torch.long)
        self.hist_rewards = torch.zeros(num_steps*num_processes, num_steps, dtype=torch.float32)
        
        self.rewards_eff = torch.zeros(num_steps*num_processes, 1)
        self.value_preds_eff = torch.zeros(num_steps*num_processes, 1)
        self.returns_eff = torch.zeros(num_steps*num_processes, 1)
        
        self.rewards_safe = torch.zeros(num_steps*num_processes, 1)
        self.value_preds_safe = torch.zeros(num_steps*num_processes, 1)
        self.returns_safe = torch.zeros(num_steps*num_processes, 1)
        
        self.steps = 0
