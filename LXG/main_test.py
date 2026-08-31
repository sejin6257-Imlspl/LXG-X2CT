import os
import csv
import argparse
import numpy as np
import torch
import imageio
import matplotlib.cm as cm

from tqdm import tqdm
from copy import deepcopy
from pathlib import Path
from omegaconf import OmegaConf
from importlib import import_module
from skimage.metrics import structural_similarity as skimage_ssim
from main import instantiate_from_config
from x2ct_nerf.modules.losses.lpips import LPIPS
from utils.logger.TestLogger import ExperimentLogger
from utils.metrics import Peak_Signal_to_Noise_Rate_2D, Structural_Similarity_slice, to8b

def compute_dice_per_class(pred, gt, num_classes, smooth=1.0):
    dice_list = []
    for c in range(num_classes):
        p = (pred == c).float()
        t = (gt == c).float()
        inter = (p * t).sum()
        card = p.sum() + t.sum()
        dice = (2.0 * inter + smooth) / (card + smooth)
        dice_list.append(dice.item())
    return dice_list


def compute_iou_per_class(pred, gt, num_classes, smooth=1.0):
    iou_list = []
    for c in range(num_classes):
        p = (pred == c)
        t = (gt == c)
        inter = (p & t).float().sum()
        union = (p | t).float().sum()
        iou = (inter + smooth) / (union + smooth)
        iou_list.append(iou.item())
    return iou_list


def compute_pixel_accuracy(pred, gt):
    return ((pred == gt).float().mean()).item()


PALETTE = np.array([
    [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255],
    [255, 255, 0], [255, 0, 255], [0, 255, 255], [255, 255, 255],
], dtype=np.uint8)


def colorize_mask_np(mask):
    mask = np.clip(mask, 0, len(PALETTE) - 1)
    return PALETTE[mask]


@torch.no_grad()
def load_config(config_path):
    return OmegaConf.load(config_path)


@torch.no_grad()
def load_vqgan(config, model_module, ckpt_path):
    model_module = model_module.split(".")
    model_module, model_class = model_module[:-1], model_module[-1]
    model_module = ".".join(model_module)
    model_module = getattr(import_module(model_module), model_class)
    model = model_module(**config.model.params)
    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    return model.eval()


@torch.no_grad()
def change_config_file_to_sorted(config, val_test):
    config['model']['params']['lossconfig'] = {'target': "taming.modules.losses.vqperceptual.DummyLoss"}
    test_path = config['data']['params']['validation']['params']['test_images_list_file'].split("/")
    config['data']['params']['validation']['params']['opt']['ct_size'] = 72
    test_path[-1] = f"{val_test}.txt"
    config['data']['params']['validation']['params']['test_images_list_file'] = "/".join(test_path)
    config['data']['params']['batch_size'] = config['input_ct_res']
    return config


@torch.no_grad()
def calculate_recon_metric(target, output, perceptual_loss_fn, ct_min_max):
    target_ = target.unsqueeze(1).repeat(1, 3, 1, 1)
    output_ = output.unsqueeze(1).repeat(1, 3, 1, 1)
    lpips = perceptual_loss_fn(target_.contiguous(), output_.contiguous()).mean()
    test_psnr = Peak_Signal_to_Noise_Rate_2D(
        target.unsqueeze(0), output.unsqueeze(0),
        PIXEL_MIN=ct_min_max[0], PIXEL_MAX=ct_min_max[1], use_real_max=True
    )
    test_ssim = Structural_Similarity_slice(
        target.unsqueeze(0).detach().cpu().numpy(),
        output.unsqueeze(0).detach().cpu().numpy(),
        PIXEL_MAX=1.0, channel_axis=False
    )
    return lpips.item(), test_psnr.item(), test_ssim.item()


@torch.no_grad()
def calculate_metric_per_patient(
    recon, gt, seg_recon, seg_gt, num_seg_classes,
    logger, ct_min_max, testsavedir, prev_patient, perceptual_loss_fn,
    rec_attn=None, seg_attn=None,
):
    patient_lpips, patient_psnr, patient_ssim = {}, {}, {}
    patient_dice, patient_iou, patient_pa = {}, {}, {}

    for axis_name in ['axial', 'coronal', 'sagittal']:
        if axis_name not in recon:
            continue

        target = gt[axis_name]
        output = recon[axis_name]
        seg_target = seg_gt.get(axis_name)
        seg_output = seg_recon.get(axis_name)

        lpips_axis, psnr_axis, ssim_axis = calculate_recon_metric(
            target, output, perceptual_loss_fn, ct_min_max
        )
        patient_lpips[axis_name] = lpips_axis
        patient_psnr[axis_name] = psnr_axis
        patient_ssim[axis_name] = ssim_axis

        if seg_target is not None and seg_output is not None:
            patient_dice[axis_name] = compute_dice_per_class(seg_output, seg_target, num_seg_classes)
            patient_iou[axis_name] = compute_iou_per_class(seg_output, seg_target, num_seg_classes)
            patient_pa[axis_name] = compute_pixel_accuracy(seg_output, seg_target)

        output_np = output.cpu().numpy()
        target_np = target.cpu().numpy()
        seg_pred_np = seg_output.cpu().numpy() if seg_output is not None else None
        seg_gt_np = seg_target.cpu().numpy() if seg_target is not None else None

        rec_attn_axis = rec_attn.get(axis_name, {}) if rec_attn else {}
        seg_attn_axis = seg_attn.get(axis_name, {}) if seg_attn else {}

        for slice_idx in range(output_np.shape[0]):
            slice_folder = f"{testsavedir}/{prev_patient}/{axis_name}_{slice_idx:03d}"
            Path(slice_folder).mkdir(exist_ok=True, parents=True)

            imageio.imwrite(f"{slice_folder}/recon.png", to8b(output_np[slice_idx]))
            imageio.imwrite(f"{slice_folder}/input.png", to8b(target_np[slice_idx]))

            if seg_pred_np is not None:
                imageio.imwrite(f"{slice_folder}/seg_pred.png", colorize_mask_np(seg_pred_np[slice_idx]))
                imageio.imwrite(f"{slice_folder}/seg_gt.png", colorize_mask_np(seg_gt_np[slice_idx]))

            for lv, attn in rec_attn_axis.items():
                if slice_idx < attn.shape[0]:
                    a = attn[slice_idx]
                    a_norm = (a - a.min()) / (a.max() - a.min() + 1e-8)
                    imageio.imwrite(f"{slice_folder}/rec_attn{lv}.png",
                                    (cm.jet(a_norm)[:, :, :3] * 255).astype(np.uint8))

            for lv, attn in seg_attn_axis.items():
                if slice_idx < attn.shape[0]:
                    a = attn[slice_idx]
                    a_norm = (a - a.min()) / (a.max() - a.min() + 1e-8)
                    imageio.imwrite(f"{slice_folder}/seg_attn{lv}.png",
                                    (cm.jet(a_norm)[:, :, :3] * 255).astype(np.uint8))

        logger.log_loss(loss_name=f"test_lpips_{axis_name}", loss=lpips_axis)
        logger.log_loss(loss_name=f"test_psnr_ct_{axis_name}", loss=psnr_axis)
        logger.log_loss(loss_name=f"test_ssim_ct_{axis_name}", loss=ssim_axis)
        if axis_name in patient_dice:
            for c in range(num_seg_classes):
                logger.log_loss(loss_name=f"test_dice_{axis_name}_c{c}", loss=patient_dice[axis_name][c])

    patient_lpips['avg'] = np.mean(list(patient_lpips.values()))
    patient_psnr['avg'] = np.mean(list(patient_psnr.values()))
    patient_ssim['avg'] = np.mean(list(patient_ssim.values()))

    if patient_dice:
        dice_avg = np.mean([patient_dice[a] for a in patient_dice], axis=0)
        iou_avg = np.mean([patient_iou[a] for a in patient_iou], axis=0)
        patient_dice['avg'] = dice_avg.tolist()
        patient_iou['avg'] = iou_avg.tolist()
        patient_pa['avg'] = np.mean(list(patient_pa.values()))
        patient_dice['avg_fg'] = float(dice_avg[1:].mean())
        patient_iou['avg_fg'] = float(iou_avg[1:].mean())

    return patient_lpips, patient_psnr, patient_ssim, patient_dice, patient_iou, patient_pa


@torch.no_grad()
def run_test(model, data, device, config, num_seg_classes, testsavedir, val_test, sub_batch_size):
    Path(testsavedir).mkdir(exist_ok=True, parents=True)
    logger = ExperimentLogger(testsavedir)
    perceptual_loss_fn = LPIPS().eval()
    ct_min_max = config['data']['params']['train']['params']['opt']['CT_MIN_MAX']

    all_lpips = {'axial': [], 'coronal': [], 'sagittal': [], 'avg': []}
    all_psnr  = {'axial': [], 'coronal': [], 'sagittal': [], 'avg': []}
    all_ssim  = {'axial': [], 'coronal': [], 'sagittal': [], 'avg': []}
    all_dice  = {a: [[] for _ in range(num_seg_classes)] for a in ['axial', 'coronal', 'sagittal', 'avg']}
    all_iou   = {a: [[] for _ in range(num_seg_classes)] for a in ['axial', 'coronal', 'sagittal', 'avg']}
    all_pa    = {'axial': [], 'coronal': [], 'sagittal': [], 'avg': []}
    all_dice_fg, all_iou_fg, all_patient_names = [], [], []

    recon, gt, seg_recon, seg_gt, rec_attn, seg_attn = {}, {}, {}, {}, {}, {}
    prev_patient = None

    def flush_patient():
        nonlocal recon, gt, seg_recon, seg_gt, rec_attn, seg_attn, prev_patient
        logger.log.write("--------------------")
        logger.log.write(f"Patient : {prev_patient}")
        p_lpips, p_psnr, p_ssim, p_dice, p_iou, p_pa = calculate_metric_per_patient(
            recon, gt, seg_recon, seg_gt, num_seg_classes,
            logger, ct_min_max, testsavedir, prev_patient, perceptual_loss_fn,
            rec_attn=rec_attn, seg_attn=seg_attn,
        )
        for key in ['axial', 'coronal', 'sagittal', 'avg']:
            if key in p_lpips:
                all_lpips[key].append(p_lpips[key])
                all_psnr[key].append(p_psnr[key])
                all_ssim[key].append(p_ssim[key])
            if key in p_dice:
                for c in range(num_seg_classes):
                    all_dice[key][c].append(p_dice[key][c])
                    all_iou[key][c].append(p_iou[key][c])
            if key in p_pa:
                all_pa[key].append(p_pa[key])
        if 'avg_fg' in p_dice:
            all_dice_fg.append(p_dice['avg_fg'])
            all_iou_fg.append(p_iou['avg_fg'])
        all_patient_names.append(prev_patient)

    for batch in tqdm(data.val_dataloader()):
        num_itr = next(iter(batch.values())).shape[0] // sub_batch_size

        file_path_ = batch['file_path_'][0].split("/")
        patient   = file_path_[-3]
        curr_axis = file_path_[-1].split("_")[0]

        test_output_img = test_target_img = None
        test_seg_pred = test_seg_gt = None
        test_rec_attn, test_seg_attn = {}, {}

        for it in range(num_itr):
            sub_batch = {k: v[it*sub_batch_size:(it+1)*sub_batch_size] for k, v in batch.items()}
            log = model.log_images(sub_batch, split='val', return_raw_seg=True)
            sub_recon  = log['reconstructions'][:, 0]
            sub_target = log['inputs'][:, 0]
            test_output_img = torch.cat((test_output_img, sub_recon), dim=0) if test_output_img is not None else sub_recon
            test_target_img = torch.cat((test_target_img, sub_target), dim=0) if test_target_img is not None else sub_target

            if 'seg_pred_raw' in log:
                sp, sg = log['seg_pred_raw'], log['seg_gt_raw']
                test_seg_pred = torch.cat((test_seg_pred, sp), dim=0) if test_seg_pred is not None else sp
                test_seg_gt   = torch.cat((test_seg_gt,   sg), dim=0) if test_seg_gt   is not None else sg

            for lv in range(3):
                if f'rec_attn{lv}' in log:
                    val = log[f'rec_attn{lv}'][:, 0].cpu()
                    test_rec_attn[lv] = torch.cat((test_rec_attn[lv], val), dim=0) if lv in test_rec_attn else val
                if f'seg_attn{lv}' in log:
                    val = log[f'seg_attn{lv}'][:, 0].cpu()
                    test_seg_attn[lv] = torch.cat((test_seg_attn[lv], val), dim=0) if lv in test_seg_attn else val

        if prev_patient is None or prev_patient == patient:
            gt[curr_axis], recon[curr_axis] = test_target_img.cpu(), test_output_img.cpu()
            if test_seg_pred is not None:
                seg_recon[curr_axis], seg_gt[curr_axis] = test_seg_pred.cpu(), test_seg_gt.cpu()
            if test_rec_attn: rec_attn[curr_axis] = test_rec_attn
            if test_seg_attn: seg_attn[curr_axis] = test_seg_attn
            prev_patient = patient
        else:
            flush_patient()
            recon, gt = {curr_axis: test_output_img.cpu()}, {curr_axis: test_target_img.cpu()}
            seg_recon, seg_gt, rec_attn, seg_attn = {}, {}, {}, {}
            if test_seg_pred is not None:
                seg_recon[curr_axis], seg_gt[curr_axis] = test_seg_pred.cpu(), test_seg_gt.cpu()
            if test_rec_attn: rec_attn[curr_axis] = test_rec_attn
            if test_seg_attn: seg_attn[curr_axis] = test_seg_attn
            prev_patient = patient

    flush_patient() 

    logger.log.write("\n========== Recon Results (mean ± std) ==========")
    for key in ['axial', 'coronal', 'sagittal', 'avg']:
        logger.log.write(f"[{key:>8}] PSNR: {np.mean(all_psnr[key]):.3f} ± {np.std(all_psnr[key]):.3f}, "
                         f"SSIM: {np.mean(all_ssim[key]):.3f} ± {np.std(all_ssim[key]):.3f}, "
                         f"LPIPS: {np.mean(all_lpips[key]):.3f} ± {np.std(all_lpips[key]):.3f}")

    logger.log.write("\n========== Seg Results (mean ± std) ==========")
    for key in ['axial', 'coronal', 'sagittal', 'avg']:
        if not all_dice[key][0]:
            continue
        logger.log.write(f"[{key:>8}] Pixel Acc: {np.mean(all_pa[key]):.4f}")
        for c in range(num_seg_classes):
            logger.log.write(f"          c{c} Dice: {np.mean(all_dice[key][c]):.4f} ± {np.std(all_dice[key][c]):.4f}, "
                             f"IoU: {np.mean(all_iou[key][c]):.4f} ± {np.std(all_iou[key][c]):.4f}")
    if all_dice_fg:
        logger.log.write(f"\n[Foreground avg over c1~c{num_seg_classes-1}]")
        logger.log.write(f"  mean Dice: {np.mean(all_dice_fg):.4f} ± {np.std(all_dice_fg):.4f}")
        logger.log.write(f"  mean IoU:  {np.mean(all_iou_fg):.4f} ± {np.std(all_iou_fg):.4f}")

    print(f"\n[RESULT] psnr={np.mean(all_psnr['avg']):.3f} ssim={np.mean(all_ssim['avg']):.3f} "
          f"lpips={np.mean(all_lpips['avg']):.3f} "
          f"dice_fg={np.mean(all_dice_fg) if all_dice_fg else 0:.4f} "
          f"iou_fg={np.mean(all_iou_fg) if all_iou_fg else 0:.4f}")

    csv_path = f"{testsavedir}/recon_metrics_per_patient.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['patient',
                         'psnr_axial', 'psnr_coronal', 'psnr_sagittal', 'psnr_avg',
                         'ssim_axial', 'ssim_coronal', 'ssim_sagittal', 'ssim_avg',
                         'lpips_axial', 'lpips_coronal', 'lpips_sagittal', 'lpips_avg'])
        for i, name in enumerate(all_patient_names):
            row = [name] + [f"{all_psnr[k][i]:.4f}" for k in ['axial','coronal','sagittal','avg']] \
                         + [f"{all_ssim[k][i]:.4f}" for k in ['axial','coronal','sagittal','avg']] \
                         + [f"{all_lpips[k][i]:.4f}" for k in ['axial','coronal','sagittal','avg']]
            writer.writerow(row)

    seg_csv_path = f"{testsavedir}/seg_metrics_per_patient.csv"
    with open(seg_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['patient', 'pa_avg', 'mean_dice_fg', 'mean_iou_fg']
        for c in range(num_seg_classes):
            header += [f'dice_avg_c{c}', f'iou_avg_c{c}']
        writer.writerow(header)
        for i, name in enumerate(all_patient_names):
            if not all_dice['avg'][0] or i >= len(all_dice['avg'][0]):
                continue
            row = [name, f"{all_pa['avg'][i]:.4f}", f"{all_dice_fg[i]:.4f}", f"{all_iou_fg[i]:.4f}"]
            for c in range(num_seg_classes):
                row += [f"{all_dice['avg'][c][i]:.4f}", f"{all_iou['avg'][c][i]:.4f}"]
            writer.writerow(row)

    print(f"CSV saved: {csv_path}")
    print(f"CSV saved: {seg_csv_path}")
    print(f"Images saved under: {testsavedir}/<patient>/<axis>_<slice>/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_dir',       type=str, required=True)
    parser.add_argument('--config_path',    type=str, required=True)
    parser.add_argument('--ckpt_path',      type=str, required=True)
    parser.add_argument('--val_test',       type=str, default='test')
    parser.add_argument('--sub_batch_size', type=int, default=None)
    parser.add_argument('--gpu',            type=int, default=0)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    config = load_config(args.config_path)
    config['model']['params']['metadata']['encoder_params']['params']['zoom_resolution_div'] = 1
    config['model']['params']['metadata']['encoder_params']['params']['zoom_min_scale'] = 0

    if args.sub_batch_size is None:
        args.sub_batch_size = config['input_ct_res']
    assert config['input_ct_res'] % args.sub_batch_size == 0

    num_seg_classes = config['model']['params'].get('num_seg_classes', 6)

    cfg = change_config_file_to_sorted(deepcopy(config), args.val_test)
    print(f"[INFO] Loading checkpoint: {args.ckpt_path}")
    model = load_vqgan(config=cfg, model_module=cfg['model']['target'], ckpt_path=args.ckpt_path).to(device)

    data = instantiate_from_config(cfg.data)
    data.prepare_data()
    data.setup()

    ckpt_name = os.path.basename(args.ckpt_path).replace(".ckpt", "")
    testsavedir = f"{args.save_dir}/{args.val_test}_3dCT/{ckpt_name}"

    run_test(model, data, device, cfg, num_seg_classes, testsavedir, args.val_test, args.sub_batch_size)
    print("\n[Done]")


if __name__ == "__main__":
    main()