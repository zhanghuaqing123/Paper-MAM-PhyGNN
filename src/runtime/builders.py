import torch.optim as optim

from src.datasets.dataset import PDEGraphDataset
from src.models.laplace_physics_model import LaplacePlusPhysicsModel
from src.models.model import AllMSELoss, Model, MyLoss
from src.models.pure_physics_model import PurePhysicsModel


def get_window_size_for_split(config, split):
    if split == 'train':
        return config['window_size']
    if split == 'val':
        return config.data.get('val_window_size', config['window_size'])
    if split == 'test':
        return config.data.get('te_window_size', config['window_size'])
    raise ValueError(f'Unknown split: {split}')


def build_dataset_kwargs(config, split, *, training=False, processed_file=None, rollout_mode=False):
    split_map = {
        'train': {
            'raw_files': config['tr_raw_data'],
            'processed_file': config['tr_processed_file'],
            'dataset_start': config['dataset_start'],
            'dataset_used': config['dataset_used'],
            'time_start': config['time_start'],
            'time_used': config['time_used'],
        },
        'val': {
            'raw_files': config['val_raw_data'],
            'processed_file': config['val_processed_file'],
            'dataset_start': config.data.get('val_dataset_start', config['dataset_start']),
            'dataset_used': config.data.get('val_dataset_used', config['dataset_used']),
            'time_start': config['val_time_start'],
            'time_used': config['val_time_used'],
        },
        'test': {
            'raw_files': config['te_raw_data'],
            'processed_file': config['te_processed_file'],
            'dataset_start': config['te_dataset_start'],
            'dataset_used': config['te_dataset_used'],
            'time_start': config['te_time_start'],
            'time_used': config['te_time_used'],
        },
    }
    if split not in split_map:
        raise ValueError(f'Unknown split: {split}')

    kwargs = {
        'root': config['data_root_dir'],
        'window_size': get_window_size_for_split(config, split),
        'dtype': config['dtype'],
        'training': training,
        'mode': 'thermal',
        'normalize': config['normalize'],
        'l_ref': config['l_ref'],
        'alpha_ref': config['alpha_ref'],
        't_ref': config['t_ref'],
        'T_ref': config['T_ref'],
        'kappa': config['kappa'],
        'rho': config['rho'],
        'cp': config['cp'],
        'h': config['h'],
        'epsilon': config['epsilon'],
        'T_inf': config['T_inf'],
        'sigma': config['sigma'],
        'dt_value': config['dt_value'],
        'time_stride': config.data.get('time_stride', 1),
        'material_liquidus_K': config.data.get('material_liquidus_K', None),
        'rollout_mode': rollout_mode,
    }
    kwargs.update(split_map[split])

    if processed_file is not None:
        kwargs['processed_file'] = processed_file
    return kwargs


def build_dataset(config, split, *, training=False, processed_file=None, rollout_mode=False):
    return PDEGraphDataset(
        **build_dataset_kwargs(
            config,
            split,
            training=training,
            processed_file=processed_file,
            rollout_mode=rollout_mode,
        )
    )


def build_model(config, device):
    if bool(config.data.get('pure_physics_mode', False)):
        return PurePhysicsModel(
            dtype=config['dtype'],
            device=device,
            integral=config['integral'],
            phys_mode=config['phys_mode'],
        )

    if bool(config.data.get('laplace_physics_mode', False)):
        return LaplacePlusPhysicsModel(
            laplace_block_config=config['laplace_block_config'],
            dtype=config['dtype'],
            device=device,
            integral=config['integral'],
            phys_mode=config['phys_mode'],
        )

    model = Model(
        encoder_config=config['encoder_config'],
        mpnn_block_config=config['mpnn_block_config'],
        decoder_config=config['decoder_config'],
        laplace_block_config=config['laplace_block_config'],
        dtype=config['dtype'],
        device=device,
        integral=config['integral'],
        phys_mode=config['phys_mode'],
        use_laplace=bool(config.data.get('use_laplace', True)),
        laplace_weight=float(config.data.get('laplace_weight', 1.0)),
    )
    model.debug_stats = bool(config.data.get('debug_stats', False))
    model.debug_detail = bool(config.data.get('debug_detail', False))
    return model


def build_loss(config):
    return AllMSELoss() if config['use_all_steps_loss'] else MyLoss()


def build_scheduler(config, optimizer):
    scheduler_type = config.data.get('scheduler_type', 'StepLR')
    if scheduler_type == 'ReduceLROnPlateau':
        plateau_verbose = config.data.get('plateau_verbose', True)
        if isinstance(plateau_verbose, str):
            plateau_verbose = plateau_verbose.lower() in ('true', '1', 'yes')
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(config.data.get('plateau_mode', 'min')),
            factor=float(config.data.get('plateau_factor', 0.5)),
            patience=int(config.data.get('plateau_patience', 20)),
            threshold=float(config.data.get('plateau_threshold', 1e-4)),
            min_lr=float(config.data.get('plateau_min_lr', 1e-7)),
            verbose=bool(plateau_verbose),
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(config.data.get('steplr_size', 100)),
            gamma=float(config.data.get('steplr_gamma', 0.9)),
        )
    return scheduler_type, scheduler
