import time
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch.utils.tensorboard import SummaryWriter
from accelerate import Accelerator
import pprint
import numpy as np
import matplotlib.pyplot as plt
from src.common.config import Config
from src.common.logger import Logger
from src.runtime.builders import build_dataset, build_model
from src.utils.utils import compute_armse


def test(model, te_loader, te_writer, device, logger):
    model.eval()

    te_num = len(te_loader)
    te_loss_list, te_armse_list = [], []
    mse_list = []
    pred_list = []
    truth_list = []
    inference_time_list = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(te_loader):
            # batch: DataBatch(y=[bxn, t, 1], pos=[bxn, 2], edge_index=[2, bxe], batch=[bxn])
            batch = batch.to(device)
            target = batch.y.transpose(0, 1)  # [t, n, 1]
            batch.y = target[0]  # [n, 1]
            graph = batch
            t = target.shape[0]
            start_time = time.time()
            U_pred = model(graph, steps=t - 1)  # [t, n, 1]
            inference_time = time.time() - start_time
            inference_time_list.append(inference_time)
            # [t, n', 1]
            target = torch.index_select(target, 1, batch.truth_index)

            # dimensionalization for thermal (inverse normalization)
            pos = torch.index_select(graph.pos, 0, graph.truth_index)
            T_ref = getattr(graph, 'T_ref', None)
            L_ref = getattr(graph, 'L_ref', None)
            if T_ref is not None:
                tref = T_ref
                if tref.dim() == 2:
                    tref = tref.unsqueeze(0).expand(U_pred.shape[0], -1, -1)
                U_pred = U_pred * tref
                target = target * tref
            if L_ref is not None:
                if L_ref.dim() == 2 and pos.dim() == 2 and pos.size(1) == 2:
                    pos = pos * L_ref

            te_loss = torch.mean(F.mse_loss(U_pred.reshape(t, -1),
                                            target.reshape(t, -1),
                                            reduction='none'), dim=1)  # [t,]
            armse = compute_armse(U_pred, target)
            info_str = '[TEST {:>2}/{}] MSE at {}t: {:.2e}, armse: {:.3f}'\
                .format(batch_idx, te_num, t, te_loss.mean(),
                        armse[-1])
            info_str += ', time: {:.2f}s'.format(inference_time)
            logger.info(info_str)
            te_writer.add_text('Results', info_str)

            te_loss_list.append(te_loss.mean())
            te_armse_list.append(armse[-1])
            mse_list.append(te_loss.detach().cpu().numpy())

            pred_np = U_pred.detach().cpu().numpy()
            truth_np = target.detach().cpu().numpy()
            pred_list.append(pred_np)
            truth_list.append(truth_np)

            plt.close('all')

    mean_loss = sum(te_loss_list) / len(te_loss_list)
    mean_armse = sum(te_armse_list) / len(te_armse_list)

    info_str = '[Test {}] Mean Loss: {:.2e}, Mean Armse: {:.3f}'\
        .format(len(te_loader), mean_loss, mean_armse)
    info_str += ', time: {:.2f}'.format(np.mean(inference_time_list))
    logger.info(info_str)
    te_writer.add_text('Results', info_str)

    return mean_loss, mean_armse


def main():
    # load and set config
    args = Config.get_parser().parse_args()
    config = Config(yaml_filename=args.filename)

    accelerator = Accelerator()
    te_writer = SummaryWriter(log_dir=config['log_dir'] + '_test')
    logger = Logger('PID %d' % accelerator.process_index)
    if accelerator.is_main_process:
        logger.info('Load config successfully!')
        logger.info(pprint.pformat(config.data))

    te_dataset = build_dataset(config, 'test')
    te_loader = DataLoader(
        dataset=te_dataset
    )

    model = build_model(config, accelerator.device)

    model = accelerator.prepare(model)
    if sum(p.numel() for p in model.parameters()) > 0:
        accelerator.load_state(input_dir=config['ckpt_path_val'])

    logger.info('Test...')
    test(
        model=model,
        te_writer=te_writer,
        te_loader=te_loader,
        device=accelerator.device,
        logger=logger
    )

    te_writer.close()
    logger.info('Done!')


if __name__ == '__main__':
    main()
