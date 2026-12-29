import time
import torch
import logging


def load_checkpoint(model, model_file, optimizer):
    logger = logging.getLogger(__name__)
    t_start = time.time()
    if isinstance(model_file, str):
        device = torch.device('cpu')
        checkpoint = torch.load(model_file, map_location=device)
        if 'state_dict' in checkpoint.keys():
            state_dict = checkpoint['state_dict']
    else:
        state_dict = model_file
    t_ioend = time.time()

    # robust optimizer loading
    ckpt_optim = checkpoint['optimizer']
    valid_optim_state = True
    
    if len(optimizer.param_groups) != len(ckpt_optim['param_groups']):
        valid_optim_state = False
        logger.warning(f"Optimizer param groups mismatch: current {len(optimizer.param_groups)}, loaded {len(ckpt_optim['param_groups'])}")
    else:
        for pg_curr, pg_ckpt in zip(optimizer.param_groups, ckpt_optim['param_groups']):
            if len(pg_curr['params']) != len(pg_ckpt['params']):
                valid_optim_state = False
                logger.warning(f"Optimizer param list length mismatch in a group")
                break
            for p_curr, p_ckpt_id in zip(pg_curr['params'], pg_ckpt['params']):
                if p_ckpt_id in ckpt_optim['state']:
                    saved_state = ckpt_optim['state'][p_ckpt_id]
                    for key in ['exp_avg', 'exp_avg_sq']:
                        if key in saved_state and saved_state[key].shape != p_curr.shape:
                            logger.warning(f"Optimizer state shape mismatch: saved {saved_state[key].shape}, current {p_curr.shape}")
                            valid_optim_state = False
                            break
                if not valid_optim_state: break
            if not valid_optim_state: break
    
    if valid_optim_state:
        try:
            optimizer.load_state_dict(ckpt_optim)
        except Exception as e:
             logger.warning(f"Failed to load optimizer state despite checks: {e}")
    else:
        logger.warning("Skipping optimizer state loading due to shape mismatch (architecture change detected).")

    model.load_state_dict(state_dict, strict=False)
    epoch = checkpoint['epoch']

    ckpt_keys = set(state_dict.keys())
    own_keys = set(model.state_dict().keys())
    missing_keys = own_keys - ckpt_keys
    unexpected_keys = ckpt_keys - own_keys

    if len(missing_keys) > 0:
        logger.warning('Missing key(s) in state_dict: {}'.format(', '.join('{}'.format(k) for k in missing_keys)))

    if len(unexpected_keys) > 0:
        logger.warning('Unexpected key(s) in state_dict: {}'.format(', '.join('{}'.format(k) for k in unexpected_keys)))

    del state_dict
    t_end = time.time()
    logger.info("Load model, Time usage: IO: {}, initialize parameters: {}".format(t_ioend - t_start, t_end - t_ioend))
    logger.info("Start train at epoch {}".format(epoch))
    return model, optimizer, epoch


def load_model(model, model_file):
    logger = logging.getLogger(__name__)
    t_start = time.time()
    if isinstance(model_file, str):
        device = torch.device('cpu')
        checkpoint = torch.load(model_file, map_location=device)
        if 'state_dict' in checkpoint.keys():
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = model_file
    t_ioend = time.time()

    epoch = checkpoint['epoch'] if 'epoch' in checkpoint.keys() else 0
    model.load_state_dict(state_dict, strict=False)

    ckpt_keys = set(state_dict.keys())
    own_keys = set(model.state_dict().keys())
    missing_keys = own_keys - ckpt_keys
    unexpected_keys = ckpt_keys - own_keys

    if len(missing_keys) > 0:
        logger.warning('Missing key(s) in state_dict: {}'.format(', '.join('{}'.format(k) for k in missing_keys)))

    if len(unexpected_keys) > 0:
        logger.warning('Unexpected key(s) in state_dict: {}'.format(', '.join('{}'.format(k) for k in unexpected_keys)))

    del state_dict
    t_end = time.time()
    logger.info("Load model, Time usage: IO: {}, initialize parameters: {}".format(t_ioend - t_start, t_end - t_ioend))
    logger.info("Current epoch is {}".format(epoch))

    return model