"""
RLHF (Reinforcement Learning with Human Feedback) 实现
包含 Reward Model 和 PPO (Proximal Policy Optimization) 算法
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from dataclasses import dataclass
from typing import Optional, List, Tuple
from model import GPT, GPTConfig


class RewardModel(nn.Module):
    """
    奖励模型：基于GPT，在模型顶部添加一个线性层输出标量奖励值
    """
    
    def __init__(self, base_model: GPT, config: Optional[GPTConfig] = None):
        super().__init__()
        self.base_model = base_model
        self.config = config or base_model.config
        
        self.reward_head = nn.Linear(self.config.n_embd, 1, bias=False)
        nn.init.normal_(self.reward_head.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, attention_mask=None):
        """
        Args:
            idx: (batch_size, sequence_length) token indices
            attention_mask: (batch_size, sequence_length) 可选的注意力掩码
        Returns:
            rewards: (batch_size,) 每个序列的奖励值
        """
        x = self.base_model.transformer.wte(idx)
        pos = torch.arange(0, idx.size(1), dtype=torch.long, device=idx.device)
        x = x + self.base_model.transformer.wpe(pos)
        x = self.base_model.transformer.drop(x)
        
        for block in self.base_model.transformer.h:
            x = block(x)
        
        x = self.base_model.transformer.ln_f(x)
        
        if attention_mask is not None:
            last_token_indices = attention_mask.sum(dim=1) - 1
            last_token_hidden = x[torch.arange(x.size(0)), last_token_indices]
        else:
            last_token_hidden = x[:, -1, :]
        
        rewards = self.reward_head(last_token_hidden).squeeze(-1)
        return rewards
    
    @classmethod
    def from_pretrained(cls, model_type: str, override_args=None):
        base_model = GPT.from_pretrained(model_type, override_args=override_args)
        return cls(base_model)
    
    def save_pretrained(self, path: str):
        torch.save({
            'base_model_state_dict': self.base_model.state_dict(),
            'reward_head_state_dict': self.reward_head.state_dict(),
            'config': self.config,
        }, path)
    
    @classmethod
    def load_pretrained(cls, path: str):
        checkpoint = torch.load(path)
        config = checkpoint['config']
        base_model = GPT(config)
        base_model.load_state_dict(checkpoint['base_model_state_dict'])
        model = cls(base_model, config)
        model.reward_head.load_state_dict(checkpoint['reward_head_state_dict'])
        return model


class PPOTrainer:
    """
    PPO Trainer: 实现PPO算法来微调语言模型
    参考：https://arxiv.org/abs/1707.06347
    """
    
    @dataclass
    class PPOConfig:
        lr: float = 1e-5
        batch_size: int = 4
        mini_batch_size: int = 1
        epochs: int = 4
        clip_range: float = 0.2
        clip_range_value: float = 0.2
        gamma: float = 1.0
        lam: float = 0.95
        entropy_coef: float = 0.0
        value_coef: float = 0.1
        max_grad_norm: float = 1.0
        target_kl: Optional[float] = 0.02
        vf_coef: float = 0.1
        
        temperature: float = 1.0
        top_k: Optional[int] = 50
        top_p: Optional[float] = 1.0
        
        use_value_head: bool = True
        value_loss_type: str = 'mse'  # 'mse' or 'huber'
    
    def __init__(self, 
                 policy_model: GPT,
                 ref_model: Optional[GPT] = None,
                 value_model: Optional[RewardModel] = None,
                 config: Optional[PPOConfig] = None):
        
        self.policy_model = policy_model
        self.ref_model = ref_model or self._create_ref_model(policy_model)
        self.value_model = value_model
        self.config = config or self.PPOConfig()
        
        self.optimizer = AdamW(
            self.policy_model.parameters(),
            lr=self.config.lr,
            betas=(0.9, 0.999)
        )
        
        if self.config.use_value_head and self.value_model is None:
            self.value_head = nn.Linear(policy_model.config.n_embd, 1, bias=False)
            nn.init.normal_(self.value_head.weight, mean=0.0, std=0.02)
            self.value_head.to(next(policy_model.parameters()).device)
        else:
            self.value_head = None
        
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False
    
    def _create_ref_model(self, model: GPT) -> GPT:
        import copy
        ref_model = copy.deepcopy(model)
        return ref_model
    
    @torch.no_grad()
    def generate_sequences(self, 
                           prompts: torch.Tensor, 
                           max_new_tokens: int,
                           pad_token_id: int = 0,
                           eos_token_id: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成序列
        Returns:
            sequences: (batch_size, prompt_length + response_length)
            attention_masks: (batch_size, prompt_length + response_length)
        """
        self.policy_model.eval()
        
        batch_size = prompts.size(0)
        prompt_length = prompts.size(1)
        
        sequences = self.policy_model.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=self.config.temperature,
            top_k=self.config.top_k
        )
        
        attention_masks = torch.ones_like(sequences)
        
        if eos_token_id is not None:
            for i in range(batch_size):
                eos_indices = (sequences[i, prompt_length:] == eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_indices) > 0:
                    first_eos_pos = prompt_length + eos_indices[0] + 1
                    if first_eos_pos < sequences.size(1):
                        attention_masks[i, first_eos_pos:] = 0
        
        return sequences, attention_masks
    
    @torch.no_grad()
    def compute_log_probs(self, 
                          model: GPT, 
                          sequences: torch.Tensor,
                          attention_masks: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算给定序列的对数概率
        Returns:
            log_probs: (batch_size, sequence_length - 1)
        """
        model.eval()
        
        idx = sequences[:, :-1]
        targets = sequences[:, 1:]
        
        logits, _ = model(idx)
        
        log_probs = F.log_softmax(logits, dim=-1)
        log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        
        if attention_masks is not None:
            log_probs = log_probs * attention_masks[:, 1:]
        
        return log_probs
    
    @torch.no_grad()
    def compute_advantages(self,
                           rewards: torch.Tensor,
                           values: Optional[torch.Tensor] = None,
                           attention_masks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算优势函数 (GAE)
        """
        if attention_masks is None:
            attention_masks = torch.ones_like(rewards)
        
        batch_size, seq_length = rewards.shape
        
        if values is not None and self.config.gamma < 1.0:
            advantages = torch.zeros_like(rewards)
            returns = torch.zeros_like(rewards)
            
            last_advantages = torch.zeros(batch_size, device=rewards.device)
            last_values = values[:, -1]
            
            for t in reversed(range(seq_length)):
                mask_t = attention_masks[:, t]
                
                if t == seq_length - 1:
                    next_values = last_values
                else:
                    next_values = values[:, t + 1]
                
                deltas = rewards[:, t] + self.config.gamma * next_values * (1 - mask_t.to(torch.float32)) - values[:, t]
                current_advantages = deltas + self.config.gamma * self.config.lam * last_advantages
                
                advantages[:, t] = current_advantages * mask_t
                returns[:, t] = (values[:, t] + advantages[:, t]) * mask_t
                
                last_advantages = torch.where(mask_t.bool(), advantages[:, t], last_advantages)
                last_values = torch.where(mask_t.bool(), values[:, t], last_values)
        else:
            advantages = rewards * attention_masks
            returns = rewards * attention_masks
        
        valid_mask = attention_masks.to(torch.bool)
        if valid_mask.any():
            mean_adv = advantages[valid_mask].mean()
            std_adv = advantages[valid_mask].std()
            advantages = torch.where(valid_mask, (advantages - mean_adv) / (std_adv + 1e-8), advantages)
        
        return advantages, returns
    
    def compute_kl_divergence(self,
                               policy_log_probs: torch.Tensor,
                               ref_log_probs: torch.Tensor) -> torch.Tensor:
        """
        计算KL散度
        """
        return (policy_log_probs - ref_log_probs).sum(dim=-1)
    
    def compute_value_loss(self,
                            values: torch.Tensor,
                            returns: torch.Tensor,
                            old_values: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算价值函数损失
        """
        if old_values is not None and self.config.clip_range_value > 0:
            value_pred_clipped = old_values + torch.clamp(
                values - old_values, -self.config.clip_range_value, self.config.clip_range_value
            )
            
            if self.config.value_loss_type == 'mse':
                value_losses = 0.5 * (values - returns) ** 2
                value_losses_clipped = 0.5 * (value_pred_clipped - returns) ** 2
            else:
                value_losses = F.smooth_l1_loss(values, returns, reduction='none')
                value_losses_clipped = F.smooth_l1_loss(value_pred_clipped, returns, reduction='none')
            
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            if self.config.value_loss_type == 'mse':
                value_loss = 0.5 * ((values - returns) ** 2).mean()
            else:
                value_loss = F.smooth_l1_loss(values, returns).mean()
        
        return value_loss
    
    def compute_policy_loss(self,
                             advantages: torch.Tensor,
                             log_probs: torch.Tensor,
                             old_log_probs: torch.Tensor,
                             attention_masks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算策略损失 (PPO-clip)
        """
        ratio = torch.exp(log_probs - old_log_probs)
        
        surr1 = ratio * advantages.unsqueeze(-1)
        surr2 = torch.clamp(ratio, 1.0 - self.config.clip_range, 1.0 + self.config.clip_range) * advantages.unsqueeze(-1)
        
        policy_loss = -torch.min(surr1, surr2)
        
        if attention_masks is not None:
            policy_loss = policy_loss * attention_masks[:, 1:].unsqueeze(-1)
            policy_loss = policy_loss.sum() / (attention_masks[:, 1:].sum() + 1e-8)
        else:
            policy_loss = policy_loss.mean()
        
        approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
        
        return policy_loss, approx_kl
    
    def compute_entropy_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """
        计算熵正则化损失
        """
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        return entropy.mean()
    
    def step(self,
             prompts: torch.Tensor,
             responses: torch.Tensor,
             rewards: torch.Tensor,
             attention_masks: Optional[torch.Tensor] = None,
             prompt_length: int = 0) -> dict:
        """
        执行一次PPO更新步骤
        
        Args:
            prompts: (batch_size, prompt_length)
            responses: (batch_size, response_length)
            rewards: (batch_size,) 每个样本的奖励
            attention_masks: (batch_size, prompt_length + response_length)
            prompt_length: 提示的长度
        
        Returns:
            stats: 训练统计信息
        """
        self.policy_model.train()
        
        batch_size = prompts.size(0)
        sequences = torch.cat([prompts, responses], dim=1)
        
        if attention_masks is None:
            attention_masks = torch.ones_like(sequences)
        
        response_length = responses.size(1)
        
        with torch.no_grad():
            old_log_probs = self.compute_log_probs(self.policy_model, sequences, attention_masks)
            ref_log_probs = self.compute_log_probs(self.ref_model, sequences, attention_masks)
            
            response_log_probs = old_log_probs[:, prompt_length - 1:]
            response_ref_log_probs = ref_log_probs[:, prompt_length - 1:]
            
            rewards_expanded = rewards.unsqueeze(1).expand(-1, response_length)
            attention_masks_response = attention_masks[:, prompt_length:]
            
            values = None
            if self.value_head is not None:
                x = self.policy_model.transformer.wte(sequences)
                pos = torch.arange(0, sequences.size(1), dtype=torch.long, device=sequences.device)
                x = x + self.policy_model.transformer.wpe(pos)
                x = self.policy_model.transformer.drop(x)
                for block in self.policy_model.transformer.h:
                    x = block(x)
                x = self.policy_model.transformer.ln_f(x)
                values = self.value_head(x).squeeze(-1)
                values = values[:, prompt_length - 1:-1]
            
            advantages, returns = self.compute_advantages(
                rewards_expanded, 
                values, 
                attention_masks_response
            )
        
        total_loss = 0
        policy_loss_total = 0
        value_loss_total = 0
        entropy_loss_total = 0
        approx_kl_total = 0
        
        for epoch in range(self.config.epochs):
            indices = torch.randperm(batch_size)
            
            for start in range(0, batch_size, self.config.mini_batch_size):
                end = min(start + self.config.mini_batch_size, batch_size)
                batch_indices = indices[start:end]
                
                batch_sequences = sequences[batch_indices]
                batch_attention_masks = attention_masks[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                logits, _ = self.policy_model(batch_sequences[:, :-1])
                log_probs = F.log_softmax(logits, dim=-1)
                log_probs = log_probs.gather(-1, batch_sequences[:, 1:].unsqueeze(-1)).squeeze(-1)
                
                response_log_probs = log_probs[:, prompt_length - 1:]
                batch_response_old_log_probs = batch_old_log_probs[:, prompt_length - 1:]
                batch_response_advantages = batch_advantages
                batch_response_returns = batch_returns
                
                policy_loss, approx_kl = self.compute_policy_loss(
                    batch_response_advantages,
                    response_log_probs,
                    batch_response_old_log_probs,
                    batch_attention_masks[:, prompt_length:]
                )
                
                value_loss = 0
                if self.value_head is not None:
                    x = self.policy_model.transformer.wte(batch_sequences)
                    pos = torch.arange(0, batch_sequences.size(1), dtype=torch.long, device=batch_sequences.device)
                    x = x + self.policy_model.transformer.wpe(pos)
                    x = self.policy_model.transformer.drop(x)
                    for block in self.policy_model.transformer.h:
                        x = block(x)
                    x = self.policy_model.transformer.ln_f(x)
                    values = self.value_head(x).squeeze(-1)
                    response_values = values[:, prompt_length - 1:-1]
                    
                    value_loss = self.compute_value_loss(
                        response_values,
                        batch_response_returns
                    )
                
                entropy_loss = 0
                if self.config.entropy_coef > 0:
                    response_logits = logits[:, prompt_length - 1:, :]
                    entropy_loss = self.compute_entropy_loss(response_logits)
                
                loss = policy_loss + self.config.vf_coef * value_loss - self.config.entropy_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                policy_loss_total += policy_loss.item()
                value_loss_total += value_loss if isinstance(value_loss, float) else value_loss.item()
                entropy_loss_total += entropy_loss if isinstance(entropy_loss, float) else entropy_loss.item()
                approx_kl_total += approx_kl.item()
        
        num_updates = self.config.epochs * math.ceil(batch_size / self.config.mini_batch_size)
        
        stats = {
            'loss': total_loss / num_updates,
            'policy_loss': policy_loss_total / num_updates,
            'value_loss': value_loss_total / num_updates,
            'entropy_loss': entropy_loss_total / num_updates,
            'approx_kl': approx_kl_total / num_updates,
        }
        
        return stats
    
    def generate_and_score(self,
                           prompts: torch.Tensor,
                           reward_model: RewardModel,
                           max_new_tokens: int,
                           pad_token_id: int = 0,
                           eos_token_id: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        生成序列并计算奖励
        """
        sequences, attention_masks = self.generate_sequences(
            prompts, max_new_tokens, pad_token_id, eos_token_id
        )
        
        rewards = reward_model(sequences, attention_masks)
        
        return sequences, rewards, attention_masks


def train_reward_model(
    model: RewardModel,
    train_dataset,
    val_dataset,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-5,
    max_grad_norm: float = 1.0,
    device: str = 'cuda'
) -> RewardModel:
    """
    训练奖励模型
    使用对比学习方法：给定两个回复，模型需要学习哪个更好
    """
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    
    optimizer = AdamW(model.parameters(), lr=lr)
    model.to(device)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch in train_loader:
            chosen_ids = batch['chosen_ids'].to(device)
            rejected_ids = batch['rejected_ids'].to(device)
            chosen_mask = batch['chosen_mask'].to(device) if 'chosen_mask' in batch else None
            rejected_mask = batch['rejected_mask'].to(device) if 'rejected_mask' in batch else None
            
            chosen_rewards = model(chosen_ids, chosen_mask)
            rejected_rewards = model(rejected_ids, rejected_mask)
            
            loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            
            total_loss += loss.item()
            correct += (chosen_rewards > rejected_rewards).sum().item()
            total += chosen_rewards.size(0)
        
        train_acc = correct / total
        
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                chosen_ids = batch['chosen_ids'].to(device)
                rejected_ids = batch['rejected_ids'].to(device)
                chosen_mask = batch['chosen_mask'].to(device) if 'chosen_mask' in batch else None
                rejected_mask = batch['rejected_mask'].to(device) if 'rejected_mask' in batch else None
                
                chosen_rewards = model(chosen_ids, chosen_mask)
                rejected_rewards = model(rejected_ids, rejected_mask)
                
                val_correct += (chosen_rewards > rejected_rewards).sum().item()
                val_total += chosen_rewards.size(0)
        
        val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {total_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
    
    return model
