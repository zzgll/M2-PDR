from __future__ import print_function
import logging
import datetime
from arguments import get_args
import os

def initialize_logger_name(args):
    algo_str = args.algo
    data_str = args.Data
    fold_str = f"Fold{args.fold}"
    
    if hasattr(args, 'eval_metric'):
        if args.eval_metric == 'ndcg_full':
            metric_str = "Full"
        else:
            metric_str = f"K{args.eval_k}"
    else:
        metric_str = "Full"

    NAME = "_".join((
        algo_str,
        data_str,
        metric_str,
        fold_str,
        f"Dim{args.model_dim}",
        f"LR{args.lr}",
        f"B{args.num_processes}",
        f"SF{args.reward_scale_factor}",
        f"LS{args.lambda_safety_reward}",
        f"BS{args.beta_safety}",
        f"AC{args.alpha_contrastive}",

        
    ))

    if args.Debug:
        NAME += "_Debug"

    return NAME

def set_logging(NAME):
    PROCESS_START_TIME = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    formatter = logging.Formatter(
        '%(asctime)s %(name)12s [%(levelname)s]\t%(message)s')
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    
    log_dir = os.path.join('./logs', "{}".format(NAME))
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    fh = logging.FileHandler(os.path.join(
        log_dir, f"{PROCESS_START_TIME}.log"))
    fh.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
        
    root_logger.addHandler(ch)
    root_logger.addHandler(fh)
    
    logger = logging.getLogger(__name__)
    logger.info("Model Name is {}".format(NAME))

    return logger