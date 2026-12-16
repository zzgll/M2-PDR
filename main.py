import copy
import glob
import os
import logging
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader, RandomSampler, random_split
import utils
from arguments import get_args
from model.Policy import *
from prepare_loader import prepare_loader 
from PPO.PPO_Agent import PPO 
from PPO.storage import RolloutStorage
from Eval.evaluation import validate 
from set_log import set_logging, initialize_logger_name
from Reward.Reward_utils import *
from results import get_result_filename
from utils import plot_training_curves

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
from torch.cuda.amp import autocast, GradScaler

def main():
    
    if torch.cuda.is_available():
        print(f"当前GPU: {torch.cuda.current_device()}")
    
    args = get_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    
    NAME = initialize_logger_name(args)
    logger = set_logging(NAME)

    if hasattr(args, 'eval_metric'):
        if args.eval_metric == 'ndcg_full':
            rank_str = "FULL"
        else:
            rank_str = f"K{args.eval_k}"
    else:
        rank_str = "FULL"
        
    utils.create_save_dir(args.saved_dir)
    model_name = NAME
    model_save_dir = os.path.join(os.getcwd(), args.saved_dir, model_name)
    utils.create_save_dir(model_save_dir)
    logger.info('model saved directory {}'.format(model_save_dir))

    (N_train, M, cell_dim, 
     drug_embs, drug_tox, 
     train_dataset, test_dataset, 
     train_input, test_input,
     train_Y, test_Y,
     overall_mean) = prepare_loader(args)

    if drug_tox is not None:
        drug_tox = drug_tox.to(device)
        args.drug_tox = drug_tox
    else:
        args.drug_tox = None

    num_workers = args.num_workers
    persistent = True if num_workers > 0 else False
    prefetch = 2 if num_workers > 0 else None

    tr_sampler = RandomSampler(train_dataset)
    train_loader = DataLoader(
        train_dataset, 
        sampler=tr_sampler, 
        num_workers=num_workers, 
        pin_memory=True,
        batch_size=args.num_processes, 
        drop_last=True, 
        persistent_workers=persistent,
        prefetch_factor=prefetch
    )
    train_eval_loader = DataLoader(
        train_dataset, 
        batch_size=args.num_processes, 
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.num_processes, 
        shuffle=False, 
        drop_last=False, 
        num_workers=num_workers, 
        pin_memory=True
    )


    if args.algo == 'ppo':

        safety_k_val = getattr(args, 'safety_k', 10)

        if hasattr(args, 'eval_metric'):
            if args.eval_metric == 'ndcg_full':
                train_col = "train_ndcg_full"
                test_col = "test_ndcg_full"
            else:
                k_val = args.eval_k
                train_col = f"train_ndcg@{k_val}"
                test_col = f"test_ndcg@{k_val}"
        
        train_tox_rate_col = f"train_toxic_rate@{safety_k_val}"
        train_avg_risk_col = f"train_avg_risk@{safety_k_val}"
        test_tox_rate_col = f"test_toxic_rate@{safety_k_val}"
        test_avg_risk_col = f"test_avg_risk@{safety_k_val}"

        os.makedirs("./results/{}".format(args.Data), exist_ok=True)
        result_file = "./results/{}/{}_PPOresult.txt".format(args.Data, model_name)
        os.makedirs(os.path.dirname(result_file), exist_ok=True)

        if (not args.resume) or (not os.path.exists(result_file)):
            with open(result_file, "w") as fp:
                header = f"epoch,{train_col},train_rewards,{train_tox_rate_col},{train_avg_risk_col},{test_col},test_rewards,{test_tox_rate_col},{test_avg_risk_col},avg_loss,avg_value_loss,avg_action_loss,avg_dis_loss,avg_cl_loss,lr\n"
                fp.write(header)
                logger.info("Result file created: {}".format(result_file))
        else:
            logger.info(f"Resuming logging to existing file: {result_file}")
            
        agent = PPO(args, N_train, M, cell_dim, drug_embs, device, 
                    drug_mean=None, overall_mean=overall_mean)
        
        total_params = sum(p.numel() for p in agent.actor_critic.parameters())

        num_steps_cell = min(args.num_steps, M)
        obs_actor_shape = cell_dim 
        obs_critic_shape = [M, 64] 
        
        rollouts = RolloutStorage(num_steps_cell, args.num_processes, obs_actor_shape, obs_critic_shape, M)
        rollouts.to(device)
        
        best_test_ndcg = 0.0
        start_epoch = 0

        if args.resume and os.path.isfile(args.resume):
            print(f"Resuming: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
            
            agent.actor_critic.load_state_dict(checkpoint['Policy_state_dict'])
            agent.optimizer.load_state_dict(checkpoint['optimizer'])
            
            best_test_ndcg = checkpoint.get('best_ndcg', 0.0)
            
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                
                if os.path.exists(result_file):
                    try:
                        with open(result_file, 'r') as f:
                            lines = f.readlines()
                        if len(lines) > 1:
                            header = lines[0]
                            valid_lines = []
                            for line in lines[1:]:
                                parts = line.strip().split(',')
                                if not parts: continue
                                try:
                                    e = int(parts[0]) 
                                    if e < start_epoch:
                                        valid_lines.append(line)
                                except ValueError:
                                    pass 
                            
                            if len(valid_lines) < len(lines) - 1:
                                with open(result_file, 'w') as f:
                                    f.write(header)
                                    f.writelines(valid_lines)
                            
                    except Exception as e:
                        print(f" {e}")
            else:
                print("警告: 检查点中未找到 'epoch'。")
        
        scaler = torch.amp.GradScaler('cuda')

        epochs = args.epochs
        
        for epoch in range(start_epoch, epochs):
            epoch_start = time.time()
            
            if args.use_linear_lr_decay:
                utils.update_linear_schedule(
                    agent.optimizer, 
                    epoch, 
                    epochs, 
                    args.lr
                )
                current_lr = agent.optimizer.param_groups[0]['lr']
            else:current_lr = args.lr
            print(f"\n>>> 开始第 {epoch}/{epochs} 个训练周期 | LR: {current_lr:.2e}")
            
            ppo_epoch_loss = []
            value_epoch_loss = []
            action_epoch_loss = []
            dist_ent_epoch_loss = []
            cl_epoch_loss = []
            

            agent.actor_critic.train()
            total_batches = len(train_loader)
            
            for i, batch in enumerate(train_loader):
                input_data, true_scores = batch 
                input_var = input_data.to(device, non_blocking=True).float()
                true_scores = true_scores.clone().detach().to(device, non_blocking=True).float()

                with torch.no_grad():
                    with torch.amp.autocast('cuda', enabled=(scaler is not None)):  
                        scores, state_rep, risk_scores = agent.actor_critic(input_var, history_info=None)
                    
                    scores = scores.squeeze(-1) 
                    
                    paths = rollouts.sample_num_steps(
                        agent, input_var, scores, true_scores, state_rep, 
                        drug_toxicity=drug_tox 
                    )
                    rollouts.sample_concatenate(paths)

                rollouts.compute_returns(args.use_gae, args.gamma, args.gae_lambda, use_proper_time_limits=False)
                
                value_loss, action_loss, dist_ent,cl_loss, total_loss = agent.update(rollouts, scaler)  
                
                ppo_epoch_loss.append(total_loss)
                value_epoch_loss.append(value_loss)
                action_epoch_loss.append(action_loss)
                dist_ent_epoch_loss.append(dist_ent)
                cl_epoch_loss.append(cl_loss)
                
                rollouts.after_update()
                rollouts.to(device)
                
                if i % 1 == 0: 
                    print(f"\r   Batch [{i+1}/{total_batches}] ", end="")
            
            avg_loss = np.mean(ppo_epoch_loss)
            avg_value_loss = np.mean(value_epoch_loss)
            avg_action_loss = np.mean(action_epoch_loss)
            avg_dis_loss = np.mean(dist_ent_epoch_loss)
            avg_cl_loss = np.mean(cl_epoch_loss)
            
            if epoch % 1 == 0:
                train_ndcg, train_rewards, train_avg_tox, train_tox_rate, _ = validate(agent, train_eval_loader, args, device)

                test_ndcg, test_rewards, test_avg_tox, test_tox_rate, _ = validate(agent, test_loader, args, device)

                with open(result_file, "a") as fp:
                    line = f"{epoch},{train_ndcg:.4f},{train_rewards:.6f},{train_tox_rate:.4f},{train_avg_tox:.4f},{test_ndcg:.4f},{test_rewards:.6f},{test_tox_rate:.4f},{test_avg_tox:.4f},{avg_loss:.4f},{avg_value_loss:.4f}, {avg_action_loss:.4f}, {avg_dis_loss:.4f}, {avg_cl_loss:.4f}, {current_lr:.2e}\n"
                    fp.write(line)
                    fp.flush()

                logger.info(f"Epoch {epoch} | "
                            f"Train: NDCG={train_ndcg:.4f}, Rew={train_rewards:.4f}, Tox_rate={train_tox_rate:.4f}, Avg_tox={train_avg_tox:.4f} | "
                            f"Test: NDCG={test_ndcg:.4f}, Rew={test_rewards:.4f}, Tox_rate={test_tox_rate:.4f}, Avg_tox={test_avg_tox:.4f} | "
                            f"Loss: Tot={avg_loss:.4f}, Val={avg_value_loss:.4f}, Act={avg_action_loss:.4f}, Ent={avg_dis_loss:.4f}, CL={avg_cl_loss:.4f}")


                is_best = test_ndcg > best_test_ndcg
                if is_best:
                    best_test_ndcg = test_ndcg
                    print(f"   ★ 新最佳测试性能: {best_test_ndcg:.4f} (保存模型)")
                    utils.save_checkpoint({
                        'epoch': epoch,
                        'Policy_state_dict': agent.actor_critic.state_dict(),
                        'best_ndcg': best_test_ndcg,
                        'optimizer': agent.optimizer.state_dict(),
                    }, True, model_save_dir, filename=f'/best_fold{args.fold}.pth.tar')

                # 定期 Checkpoint (每 save_interval 轮保存一次)
                if (epoch % args.save_interval == 0) and args.saved_dir != "":
                    utils.save_checkpoint({
                        'epoch': epoch,
                        'Policy_state_dict': agent.actor_critic.state_dict(),
                        'best_ndcg': best_test_ndcg,
                        'optimizer': agent.optimizer.state_dict(),
                    }, False, model_save_dir, filename='/checkpoint.{0:03d}.tar'.format(epoch))

            if epoch >= 0 and epoch % 10 == 0:
                try:
                    plot_training_curves(result_file, model_save_dir, model_name)
                except Exception as e:
                    print(f" {e}")

        try:
            plot_training_curves(result_file, model_save_dir, model_name + "_final")
        except:
            pass
        
        print(f"\n****** 最终最佳测试结果 (Fold {args.fold}) ******")
        print(f"Peak Test NDCG: {best_test_ndcg:.4f}")
        print("*********************************************")
        
    return best_test_ndcg 

if __name__ == "__main__":
    main()