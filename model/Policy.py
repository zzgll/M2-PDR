import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class FeatureAdapter(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super(FeatureAdapter, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    def forward(self, x): return self.net(x)

class HistoryPreferenceModule(nn.Module):
    def __init__(self, input_dim, hidden_dim, device):
        super(HistoryPreferenceModule, self).__init__()
        self.device = device
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.gamma_reward = nn.Parameter(torch.tensor(1.0))
        self.beta_position = nn.Parameter(torch.tensor(1.0))

    def forward(self, history_embs, history_rewards):
        if history_embs is None or history_embs.size(1) == 0:
            batch_size = history_rewards.size(0) if history_rewards is not None else 1
            return torch.zeros(batch_size, self.gru.input_size, device=self.device)

        B, T, _ = history_embs.size()
        gru_out, _ = self.gru(history_embs)
        
        reward_score = self.gamma_reward * history_rewards
        positions = torch.arange(T, device=self.device).float().unsqueeze(0).expand(B, -1)
        pos_score = self.beta_position * (positions / (T + 1e-5))
        
        attn_weights = F.softmax(reward_score + pos_score, dim=1).unsqueeze(2)
        h_hist = torch.sum(attn_weights * gru_out, dim=1)
        return h_hist

class ListwiseInteractionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(ListwiseInteractionLayer, self).__init__()
        self.fusion_net = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, cell_feat, drug_feats, hist_feat):
        # cell: [B, D], drug: [B, M, D], hist: [B, D]
        B, M, D = drug_feats.size()

        cell_ex = cell_feat.unsqueeze(1).expand(-1, M, -1) # [B, M, D]
        hist_ex = hist_feat.unsqueeze(1).expand(-1, M, -1) # [B, M, D]
        
        #[Cell, Drug, History]
        combined = torch.cat([cell_ex, drug_feats, hist_ex], dim=-1) # [B, M, 3D]
        interaction = self.fusion_net(combined) # [B, M, D]
        
        # Gate * Interaction + (1-Gate) * Original_Drug
        gate = self.gate_net(torch.cat([interaction, drug_feats], dim=-1))
        out = gate * interaction + (1 - gate) * drug_feats
        
        return self.norm(out)

# === Actor  ===
class Deep_Policy(nn.Module):
    def __init__(self, N, M, cell_raw_dim, drug_raw_dim, args, device, drug_embs_tensor=None):
        super(Deep_Policy, self).__init__()
        self.device = device
        self.M = M
        self.args = args
        self.d_model = args.model_dim
        
        self.cell_adapter = FeatureAdapter(cell_raw_dim, self.d_model)
        self.drug_adapter = FeatureAdapter(drug_raw_dim, self.d_model)
        
        if drug_embs_tensor is not None:
            self.drug_embedding = nn.Embedding.from_pretrained(drug_embs_tensor.float(), freeze=True)
        else:
            self.drug_embedding = nn.Embedding(M, drug_raw_dim)
            
        self.history_module = HistoryPreferenceModule(self.d_model, self.d_model, device)
        self.interaction_module = ListwiseInteractionLayer(self.d_model, args.num_attention_heads)
        
        self.state_net = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 64)
        )
        self.classifier = nn.Linear(64, 1)

        # === Projection Head ===
        self.projection_head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32) 
        )
        
        self.apply(weights_init)
        nn.init.constant_(self.classifier.bias, 10.0)
    

    def forward(self, input, history_info=None):
        input = input.float()
        B = input.size(0)
        
        cell_raw = input[:, 0, :-1] 
        drug_indices = input[:, :, -1].long()
        
        cell_feat = self.cell_adapter(cell_raw)
        drug_raw = self.drug_embedding(drug_indices)
        drug_feats = self.drug_adapter(drug_raw)
        
        if history_info and 'drug_idxs' in history_info:
            h_raw = self.drug_embedding(history_info['drug_idxs'].long())
            h_emb = self.drug_adapter(h_raw)
            h_vec = self.history_module(h_emb, history_info['rewards'])
        else:
            h_vec = torch.zeros(B, self.d_model, device=self.device)
            
        combined = self.interaction_module(cell_feat, drug_feats, h_vec)
        state_rep = self.state_net(combined)

        scores = self.classifier(state_rep)

        proj_feat = self.projection_head(state_rep)
        
        return scores, state_rep, proj_feat

#  Critic 
class ValueNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super(ValueNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.apply(weights_init)

    def forward(self, x): return self.net(x)


# PPO Policy Wrapper 
class PPO_Policy(nn.Module):
    def __init__(self, N, M, cell_raw_dim, drug_raw_dim, drug_embs_tensor, args, device):
        super(PPO_Policy, self).__init__()

        self.actor = Deep_Policy(N, M, cell_raw_dim, drug_raw_dim, args, device, drug_embs_tensor)        

        self.state_dim = 64
        
        # Critic 1: Efficacy
        self.critic_eff = ValueNet(self.state_dim)
        
        # Critic 2: Safety
        self.critic_safe = ValueNet(self.state_dim)

    def forward(self, input, history_info=None):
        return self.actor(input, history_info)

    def get_value_from_actor(self, state_rep):
        state_agg = torch.mean(state_rep, dim=1)
        return self.critic(state_agg)

    def get_values(self, state_rep):

        state_agg = torch.mean(state_rep, dim=1) # [B, 64]
        
        val_eff = self.critic_eff(state_agg)
        val_safe = self.critic_safe(state_agg)
        
        return val_eff, val_safe

    def _align_masks(self, scores, masks):
        if masks.dim() < scores.dim():
            masks = masks.unsqueeze(-1)
        if scores.dim() < masks.dim():
            scores = scores.unsqueeze(-1)
        return scores, masks

    def sample_action(self, scores, filter_masks):
        scores, filter_masks = self._align_masks(scores, filter_masks)
        logits = scores + filter_masks
        if logits.dim() == 3 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
            
        probs = F.softmax(logits, dim=-1)
        if torch.isnan(probs).any():
            probs = torch.nan_to_num(probs, nan=1e-8)
            probs = probs / probs.sum(dim=-1, keepdim=True)
            
        dist = torch.distributions.Categorical(probs)
        return dist.sample(), torch.zeros(scores.size(0), dtype=torch.bool, device=scores.device)

    def get_log_prob(self, scores, filter_masks, actions):
        scores, filter_masks = self._align_masks(scores, filter_masks)
        logits = scores + filter_masks
        if logits.dim() == 3 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
            
        dist = torch.distributions.Categorical(logits=logits)
        if actions.dim() > 1: actions = actions.squeeze(-1)
        return dist.log_prob(actions).unsqueeze(-1), dist.entropy().unsqueeze(-1)

    def evaluate_actions(self, obs_actor, filter_masks, actions, history_info=None):
        device = obs_actor.device
        B = obs_actor.size(0)
        M = self.actor.M  
        
        cell_expanded = obs_actor.unsqueeze(1).expand(B, M, -1)
        drug_indices = torch.arange(M, device=device).view(1, M, 1).expand(B, M, 1).float()
        full_input = torch.cat([cell_expanded, drug_indices], dim=-1)
        
        scores, state_rep, proj_feat = self.forward(full_input, history_info)

        val_eff, val_safe = self.get_values(state_rep)
        
        log_probs, entropy = self.get_log_prob(scores, filter_masks, actions)
        
        return val_eff, val_safe, log_probs, entropy, proj_feat


