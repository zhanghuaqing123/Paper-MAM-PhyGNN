# cd /data/zhq29/phyMPGN_orignal/thermal/
# 
# 多GPU训练accelerate launch --config_file configs/accelerate.yaml train.py --file /data/zhq29/phyMPGN_orignal/thermal_new_lpbf/configs/train_thermal_for_new_lpbf_optuna_A113_2case.yaml
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = "4,5,6,7"
import time
import json
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from accelerate import Accelerator
import pprint


from src.common.config import Config
from src.common.logger import Logger
from src.utils.utils import AverageMeter, NodeType, NodeTypeThermal
from src.datasets.dataset import PDEGraphDataset
from src.runtime.builders import (
    build_dataset,
    build_dataset_kwargs,
    build_loss,
    build_model,
    build_scheduler,
)
from test import test

DEFAULT_MIN_VAL_LOSS = 1e6


def ensure_training_output_dirs(config):
    config_data = getattr(config, 'data', config)
    paths = [
        config_data.get('work_path'),
        os.path.dirname(config_data.get('log_file', '')),
        config_data.get('log_dir', '') + '_train',
        config_data.get('log_dir', '') + '_val',
        config_data.get('log_dir', '') + '_test',
        os.path.dirname(config_data.get('ckpt_path_tr', '')),
        os.path.dirname(config_data.get('ckpt_path_val', '')),
    ]
    for path in paths:
        if path:
            os.makedirs(path, exist_ok=True)


def build_dataset_with_main_process_cache(accelerator, **dataset_kwargs):
    if accelerator.is_main_process:
        PDEGraphDataset(**dataset_kwargs)
    accelerator.wait_for_everyone()
    return PDEGraphDataset(**dataset_kwargs)


def get_best_val_meta_path(ckpt_path_val):
    if ckpt_path_val is None:
        return None
    return f'{ckpt_path_val}.best.json'


def load_best_val_state(ckpt_path_val):
    meta_path = get_best_val_meta_path(ckpt_path_val)
    if meta_path is None or (not os.path.exists(meta_path)):
        return None

    with open(meta_path, 'r', encoding='utf-8') as f:
        state = json.load(f)

    if 'best_val_loss' not in state:
        return None

    state['best_val_loss'] = float(state['best_val_loss'])
    if state.get('best_epoch') is not None:
        state['best_epoch'] = int(state['best_epoch'])
    return state


def save_best_val_state(ckpt_path_val, best_val_loss, best_epoch):
    meta_path = get_best_val_meta_path(ckpt_path_val)
    if meta_path is None:
        return

    meta_dir = os.path.dirname(meta_path)
    if meta_dir:
        os.makedirs(meta_dir, exist_ok=True)

    state = {
        'best_val_loss': float(best_val_loss),
        'best_epoch': None if best_epoch is None else int(best_epoch),
        'updated_at': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
    }
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, ensure_ascii=True)


def log_warning(logger, message):
    if logger is None:
        return
    if hasattr(logger, 'warning'):
        logger.warning(message)
    elif hasattr(logger, 'warn'):
        logger.warn(message)
    else:
        logger.info(message)


def initialize_best_val_state_for_resume(accelerator, logger, model, val_loader, loss_func,
                                         ckpt_path_tr, ckpt_path_val, val_writer=None,
                                         eval_fn=None):
    if eval_fn is None:
        eval_fn = val_evaluate

    best_state = load_best_val_state(ckpt_path_val)
    if best_state is not None:
        if accelerator.is_main_process and logger is not None:
            logger.info(
                'Resume best-val state loaded from {} | best_val_loss={:.6e}, best_epoch={}'.format(
                    get_best_val_meta_path(ckpt_path_val),
                    best_state['best_val_loss'],
                    best_state.get('best_epoch')
                )
            )
        return float(best_state['best_val_loss'])

    if ckpt_path_val is not None and os.path.exists(ckpt_path_val):
        if accelerator.is_main_process and logger is not None:
            log_warning(
                logger,
                'Best-val metadata missing. Recovering historical best loss by evaluating ckpt_path_val once.'
            )
        accelerator.wait_for_everyone()
        accelerator.load_state(input_dir=ckpt_path_val)
        recovered = eval_fn(
            accelerator=accelerator,
            model=model,
            val_loader=val_loader,
            loss_func=loss_func,
            min_val_loss=DEFAULT_MIN_VAL_LOSS,
            ckpt_path_val=None,
            val_writer=val_writer,
            global_step=None,
            epoch=None
        )
        best_val_loss = float(recovered[0] if isinstance(recovered, tuple) else recovered)
        accelerator.wait_for_everyone()
        accelerator.load_state(input_dir=ckpt_path_tr)
        if accelerator.is_main_process:
            save_best_val_state(ckpt_path_val, best_val_loss=best_val_loss, best_epoch=None)
            if logger is not None:
                logger.info(
                    'Recovered historical best val loss from ckpt_path_val: {:.6e}'.format(best_val_loss)
                )
        accelerator.wait_for_everyone()
        return best_val_loss

    if accelerator.is_main_process and logger is not None:
        log_warning(
            logger,
            'continuous_train is enabled, but no best-val metadata or ckpt_path_val exists. '
            'Best validation tracking will restart from {:.1e}.'.format(DEFAULT_MIN_VAL_LOSS)
        )
    return DEFAULT_MIN_VAL_LOSS


def train(model, accelerator, tr_writer, val_writer, tr_loader, val_loader, epochs, loss_func, \
          optimizer, scheduler, scheduler_type, ckpt_path_val, ckpt_path_tr, logger, start_epoch,
          min_val_loss_init=DEFAULT_MIN_VAL_LOSS):
    min_val_loss = float(min_val_loss_init)
    batch_time = AverageMeter()
    data_time = AverageMeter()
    
    # Global step counter for detailed logging
    global_step = 0

    for epoch in range(start_epoch, epochs+start_epoch):
        total_loss = 0
        total_grad_norm = 0
        end = time.time()
        for batch_idx, batch in enumerate(tr_loader):
            optimizer.zero_grad()

            # measure data loading time
            data_time.update(time.time() - end)
            model.train()

            # BatchData(edge_index, y=[n, t, d], pos, rel_pos, distance, batch)
            target = batch.y.transpose(0, 1)  # [t, n, d]
            batch.y = target[0]  # [n, d]
            graph = batch
            t = target.shape[0]
            U_pred = model(graph, steps=t-1)   # [t, bxn, d]
            
            target = torch.index_select(target, 1, batch.truth_index)  # [t, n', 2]
            # Thermal task: prefer INNER nodes; fallback to all nodes if none
            inner_mask = (graph.node_type == getattr(NodeTypeThermal, 'INNER', NodeType.NORMAL))
            mask = inner_mask if torch.any(inner_mask) else None
            # print(U_pred, target.shape, mask)
            # print("has_nan_before_loss:",
            #         torch.isnan(U_pred).any().item(),
            #         torch.isnan(target).any().item(),
            #         torch.isnan(batch.y).any().item())
            tr_batch_loss = loss_func(U_pred, target, mask)
            
            # NaN detection
            if torch.isnan(tr_batch_loss).any():
                if accelerator.is_main_process:
                    logger.error(f'[Epoch {epoch}, Batch {batch_idx}] Loss is NaN, training terminated.')
                raise RuntimeError(f'Loss is NaN at epoch {epoch}, batch {batch_idx}')

            # Backward and optimize
            accelerator.backward(tr_batch_loss)
            
            # Calculate gradient norm BEFORE optimizer step and clipping
            if accelerator.is_main_process:
                # Total gradient norm
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** (1. / 2)
                
                # Laplace block grad norm
                try:
                    lap_sum_sq = 0.0
                    for p in model.laplace_block.parameters():
                        if p.grad is not None:
                            lap_sum_sq += p.grad.data.norm(2).item() ** 2
                    laplace_grad_norm = lap_sum_sq ** 0.5
                except Exception:
                    laplace_grad_norm = 0.0
                
                # GNN blocks grad norm (all parameters except Laplace)
                try:
                    gnn_sum_sq = 0.0
                    for name, p in model.named_parameters():
                        if 'laplace_block' not in name and p.grad is not None:
                            gnn_sum_sq += p.grad.data.norm(2).item() ** 2
                    gnn_grad_norm = gnn_sum_sq ** 0.5
                except Exception:
                    gnn_grad_norm = 0.0
            
            # Gradient Clipping before optimizer step - more aggressive clipping for thermal stability
            if accelerator.sync_gradients:
                max_norm = 0.15  # Reduced from 0.15 to 0.1 for better thermal stability
                accelerator.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            optimizer.step()
            
            with torch.no_grad():
                total_loss = total_loss + tr_batch_loss.item()
            
            # Record loss at step level (every batch) - only to TensorBoard, not to log
            if accelerator.is_main_process:
                global_step += 1
                tr_writer.add_scalar('Loss/Train_Step', tr_batch_loss.item(), global_step)
                tr_writer.add_scalar('Learning_Rate/Step', optimizer.param_groups[0]['lr'], global_step)
                tr_writer.add_scalar('Gradient_Norm/Step', total_norm, global_step)
                tr_writer.add_scalar('Gradient_Norm/Laplace_Step', laplace_grad_norm, global_step)
                tr_writer.add_scalar('Gradient_Norm/GNN_Step', gnn_grad_norm, global_step)
                tr_writer.add_scalar('Gradient_Norm/Ratio_GNN_to_Laplace', gnn_grad_norm/(laplace_grad_norm+1e-12), global_step)
                
                # Accumulate gradient norm for epoch-level logging
                total_grad_norm += total_norm
                
                # Step-level logging disabled to keep log clean
                # Only epoch-level info will be logged to file

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

        mean_loss = total_loss / len(tr_loader)
        if accelerator.is_main_process:
            tr_writer.add_scalar('Loss', mean_loss, epoch)

        if epoch == start_epoch or epoch % 1 == 0:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                # save state
                accelerator.save_state(output_dir=ckpt_path_tr)
            # evaluate
            val_mean_loss, min_val_loss, is_min = val_evaluate(
                accelerator=accelerator,
                model=model,
                val_loader=val_loader,
                loss_func=loss_func,
                min_val_loss=min_val_loss,
                ckpt_path_val=ckpt_path_val,
                val_writer=val_writer,
                global_step=global_step,
                epoch=epoch
            )
            if accelerator.is_main_process:
                val_writer.add_scalar('Loss', val_mean_loss, epoch)
            
            # Step scheduler on every rank so distributed optimizer state stays aligned.
            val_mean_loss = step_scheduler_distributed(
                accelerator=accelerator,
                scheduler=scheduler,
                scheduler_type=scheduler_type,
                val_mean_loss=val_mean_loss
            )

            time_str = '[Epoch {:>4}/{}] Batch Time: {:.3f} ({:.3f}) \tData Time: {:.3f} ({:.3f})'\
                .format(epoch, start_epoch+epochs-1, batch_time.val, batch_time.avg, data_time.val,\
                        data_time.avg)
            info_str = '[Epoch {:>4}/{}] tr_loss: {:.2e} \t\tval_loss: {:.2e} {}'\
                .format(epoch, start_epoch+epochs-1, mean_loss, val_mean_loss, '{}')
            if is_min:
                info_str = info_str.format('[MIN]')
            else:
                info_str = info_str.format('     ')

            if accelerator.is_main_process:
                logger.info(time_str)
                logger.info(info_str)
                # Log current learning rate
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f'[Epoch {epoch:>4}/{start_epoch+epochs-1}] Learning Rate: {current_lr:.8e}')
                tr_writer.add_scalar('Learning_Rate', current_lr, epoch)
                # Log average gradient norm for this epoch
                mean_grad_norm = total_grad_norm / len(tr_loader)
                logger.info(f'[Epoch {epoch:>4}/{start_epoch+epochs-1}] Gradient Norm: {mean_grad_norm:.8e}')
                tr_writer.add_scalar('Gradient_Norm', mean_grad_norm, epoch)
            accelerator.wait_for_everyone()


def val_evaluate(accelerator, model, val_loader, loss_func, min_val_loss, ckpt_path_val,
                 val_writer=None, global_step=None, epoch=None):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            # batch: DataBatch(y=[bxn, t, d], pos=[bxn, 2], edge_index=[2, bxe], batch=[bxn])
            target = batch.y.transpose(0, 1)  # [t, n, d]
            # print(target.shape)
            batch.y = target[0]  # [n, d]
            # print(batch.y.shape)
            graph = batch
            t = target.shape[0]
            U_pred = model(graph, steps=t - 1)  # [t, n, d]
            # print(U_pred.shape)
            target = torch.index_select(target, 1, batch.truth_index)  # [t, n', 2]
            # print(target.shape)
            # Thermal validation mask with fallback
            inner_mask = (graph.node_type == getattr(NodeTypeThermal, 'INNER', NodeType.NORMAL))
            mask = inner_mask if torch.any(inner_mask) else None
            # print(U_pred.shape, target.shape, mask)
            cur_val_loss = loss_func(U_pred, target, mask)
            # gather loss from all devices
            gathered_cur_val_loss = accelerator.gather_for_metrics(cur_val_loss)
            val_loss += torch.mean(gathered_cur_val_loss).item()
            
            # Record validation loss at step level if writer and step provided
            if accelerator.is_main_process and val_writer is not None and global_step is not None:
                val_writer.add_scalar('Loss/Val_Step', torch.mean(gathered_cur_val_loss).item(), global_step)
                
        val_mean_loss = val_loss / len(val_loader)

    is_min = False
    if val_mean_loss < min_val_loss:
        min_val_loss = val_mean_loss
        is_min = True
        if accelerator.is_main_process and ckpt_path_val is not None:
            accelerator.save_state(output_dir=ckpt_path_val)
            save_best_val_state(ckpt_path_val, best_val_loss=min_val_loss, best_epoch=epoch)

    return val_mean_loss, min_val_loss, is_min


def step_scheduler_distributed(accelerator, scheduler, scheduler_type, val_mean_loss):
    accelerator.wait_for_everyone()
    if scheduler_type == 'ReduceLROnPlateau':
        metric = torch.tensor(val_mean_loss, device=accelerator.device, dtype=torch.float32)
        synced_metric = accelerator.reduce(metric, reduction='mean')
        scheduler.step(float(synced_metric.item()))
        return float(synced_metric.item())
    scheduler.step()
    return val_mean_loss


def main():
    # load and set config
    args = Config.get_parser().parse_args()
    config = Config(yaml_filename=args.filename)
    ensure_training_output_dirs(config)

    # Optional: select GPU(s) via config['gpu'] (e.g., "0" or "0,1").
    # Falls back to existing CUDA_VISIBLE_DEVICES if not provided.
    # gpu_ids = str(config.data.get('gpu', os.environ.get('CUDA_VISIBLE_DEVICES', ''))).strip()
    # if gpu_ids:
    accelerator = Accelerator()
    tr_writer = SummaryWriter(log_dir=config['log_dir'] + '_train')
    val_writer = SummaryWriter(log_dir=config['log_dir'] + '_val')

    logger = Logger('PID %d' % accelerator.process_index, file=config['log_file'])
    if accelerator.is_main_process:
        logger.info('Load config successfully!')
        logger.info(pprint.pformat(config.data))

    tr_dataset_kwargs = build_dataset_kwargs(config, 'train', training=True)
    tr_dataset = build_dataset_with_main_process_cache(
        accelerator,
        **tr_dataset_kwargs
    )

    tr_loader = DataLoader(
        dataset=tr_dataset,
        shuffle=config['window_shuffle'],
        batch_size=config['batch_size'],
        # num_workers=config['num_workers'],
        pin_memory=True
    )

    val_dataset_kwargs = build_dataset_kwargs(config, 'val')
    val_dataset = build_dataset_with_main_process_cache(
        accelerator,
        **val_dataset_kwargs
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        shuffle=config['window_shuffle'],
        batch_size=config['batch_size'],
        # num_workers=config['num_workers'],
        pin_memory=True
    )

    if accelerator.is_main_process:
        logger.info('Num of datasets: {}'.format(tr_dataset.dataset_used))

    # Check ablation mode
    pure_physics_mode = bool(config.data.get('pure_physics_mode', False))
    laplace_physics_mode = bool(config.data.get('laplace_physics_mode', False))
    
    model = build_model(config, accelerator.device)

    if pure_physics_mode:
        if accelerator.is_main_process:
            logger.info('=' * 60)
            logger.info('ABLATION STUDY: Pure Physics Baseline')
            logger.info('=' * 60)
            logger.info('Model: PurePhysicsModel (no trainable parameters)')
            logger.info('Equation: dT/dt = α∇²T + Q + boundary_terms')
            logger.info('Parameters: 0 (pure numerical solver)')
            logger.info('Training: SKIPPED (no parameters to optimize)')
            logger.info('=' * 60)
    elif laplace_physics_mode:
        if accelerator.is_main_process:
            logger.info('=' * 60)
            logger.info('ABLATION STUDY: Laplace Block + Physics')
            logger.info('=' * 60)
            logger.info('Model: LaplacePlusPhysicsModel')
            logger.info('Components: Laplace Block (trainable) + Physical Operator')
            logger.info('Removed: MPNN, Encoder, Decoder')
            total, _, laplace = model.count_parameters()
            logger.info('Parameters: {} (Laplace Block only)'.format(total))
            logger.info('Training: ENABLED (optimizing Laplace Block)')
            logger.info('=' * 60)
    else:
        if accelerator.is_main_process:
            total, mpnn, laplace = model.count_parameters()
            logger.info('Parameters: {} ({} + {})'.format(total, mpnn, laplace))
            logger.info(f"Use Laplace: {getattr(model, 'use_laplace', True)} | Laplace Weight: {getattr(model, 'laplace_weight', 1.0):.3f}")

    # Handle different ablation modes
    if pure_physics_mode:
        if accelerator.is_main_process:
            logger.info('Pure physics mode: Skipping training and optimizer setup')
            logger.info('Preparing model for direct evaluation...')
        
        # Loss function for evaluation
        loss_func = build_loss(config)
        
        # Prepare model (no optimizer/scheduler needed)
        model, val_loader = accelerator.prepare(model, val_loader)
        
        if accelerator.is_main_process:
            logger.info('Evaluating pure physics baseline on validation set...')
            
            # Evaluate on validation set
            val_mean_loss = val_evaluate(
                accelerator=accelerator,
                model=model,
                val_loader=val_loader,
                loss_func=loss_func,
                min_val_loss=1e6,
                ckpt_path_val=None,  # No checkpoint saving
                val_writer=val_writer,
                global_step=0
            )[0]
            
            logger.info('=' * 60)
            logger.info(f'Pure Physics Baseline - Validation Loss: {val_mean_loss:.6e}')
            logger.info('=' * 60)
            val_writer.add_scalar('Loss', val_mean_loss, 0)
    elif laplace_physics_mode:
        # Laplace+Physics mode: needs training
        if accelerator.is_main_process:
            logger.info('Laplace+Physics mode: Training Laplace Block parameters')
        
        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
        loss_func = build_loss(config)
        scheduler_type, scheduler = build_scheduler(config, optimizer)
        
        model, optimizer, tr_loader, val_loader, scheduler = accelerator.prepare(
            model, optimizer, tr_loader, val_loader, scheduler
        )

        min_val_loss_init = DEFAULT_MIN_VAL_LOSS
        if config['continuous_train']:
            accelerator.load_state(input_dir=config['ckpt_path_tr'])
            if accelerator.is_main_process:
                logger.info(
                    'Resume mode enabled: model/optimizer/scheduler restored from ckpt_path_tr.'
                )
                logger.info(
                    'Epoch numbering still follows config["start_epoch"]; it is not recovered from checkpoint.'
                )
            min_val_loss_init = initialize_best_val_state_for_resume(
                accelerator=accelerator,
                logger=logger,
                model=model,
                val_loader=val_loader,
                loss_func=loss_func,
                ckpt_path_tr=config['ckpt_path_tr'],
                ckpt_path_val=config['ckpt_path_val'],
                val_writer=val_writer
            )

        if accelerator.is_main_process:
            logger.info('Train Laplace Block...')

        train(
            model=model,
            accelerator=accelerator,
            tr_writer=tr_writer,
            val_writer=val_writer,
            tr_loader=tr_loader,
            val_loader=val_loader,
            epochs=config['epochs'],
            loss_func=loss_func,
            optimizer=optimizer,
            scheduler=scheduler,
            scheduler_type=scheduler_type,
            ckpt_path_val=config['ckpt_path_val'],
            ckpt_path_tr=config['ckpt_path_tr'],
            logger=logger,
            start_epoch=config['start_epoch'],
            min_val_loss_init=min_val_loss_init
        )
    else:
        # Normal training mode with neural network
        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
        loss_func = build_loss(config)
        scheduler_type, scheduler = build_scheduler(config, optimizer)
        
        model, optimizer, tr_loader, val_loader, scheduler = accelerator.prepare(
            model, optimizer, tr_loader, val_loader, scheduler
        )

        min_val_loss_init = DEFAULT_MIN_VAL_LOSS
        if config['continuous_train']:
            accelerator.load_state(input_dir=config['ckpt_path_tr'])
            if accelerator.is_main_process:
                logger.info('Resume mode enabled: model/optimizer/scheduler restored from ckpt_path_tr.')
                logger.info(
                    'Epoch numbering still follows config["start_epoch"]; it is not recovered from checkpoint.'
                )
            min_val_loss_init = initialize_best_val_state_for_resume(
                accelerator=accelerator,
                logger=logger,
                model=model,
                val_loader=val_loader,
                loss_func=loss_func,
                ckpt_path_tr=config['ckpt_path_tr'],
                ckpt_path_val=config['ckpt_path_val'],
                val_writer=val_writer
            )

        if accelerator.is_main_process:
            logger.info('Train...')

        train(
            model=model,
            accelerator=accelerator,
            tr_writer=tr_writer,
            val_writer=val_writer,
            tr_loader=tr_loader,
            val_loader=val_loader,
            epochs=config['epochs'],
            loss_func=loss_func,
            optimizer=optimizer,
            scheduler=scheduler,
            scheduler_type=scheduler_type,
            ckpt_path_val=config['ckpt_path_val'],
            ckpt_path_tr=config['ckpt_path_tr'],
            logger=logger,
            start_epoch=config['start_epoch'],
            min_val_loss_init=min_val_loss_init
        )

    if accelerator.is_main_process:
        te_dataset = build_dataset(config, 'test')
        te_loader = DataLoader(
            dataset=te_dataset
        )

        # test in single GPU
        if laplace_physics_mode or (not pure_physics_mode and not laplace_physics_mode):
            # Load best checkpoint for models with trainable parameters
            # - laplace_physics_mode: load Laplace Block weights
            # - full model: load all weights
            # - pure_physics_mode: skip (no parameters)
            accelerator.load_state(input_dir=config['ckpt_path_val'])
        
        te_writer = SummaryWriter(log_dir=config['log_dir'] + '_test')
        logger.info('Test...')

        test(
            model=model,
            te_writer=te_writer,
            te_loader=te_loader,
            device=accelerator.device,
            logger=logger
        )

        tr_writer.close()
        val_writer.close()
        te_writer.close()

        logger.info('Done!')


if __name__ == '__main__':
    main()
