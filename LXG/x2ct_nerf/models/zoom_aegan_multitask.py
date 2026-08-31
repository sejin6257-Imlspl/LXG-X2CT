import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Resize
import wandb
from x2ct_nerf.models.zoom_aegan import INRAEZoomModel
from x2ct_nerf.modules.losses.seg_loss import SegLoss
import csv
import os


class INRAEZoomMultiTaskModel(INRAEZoomModel):

    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 num_seg_classes,
                 seg_decoder_params=None,
                 lambda_rec=1.0,
                 lambda_seg=1.0,
                 lambda_cons=0.1,
                 gradnorm_alpha=0.4,     
                 gradnorm_lr=0.025,     
                 seg_loss_config=None,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 kl_weight=1e-8,
                 remap=None,
                 metadata={},
                 ):
        super().__init__(ddconfig, lossconfig, n_embed, embed_dim,
                         ckpt_path=None, ignore_keys=ignore_keys,
                         image_key=image_key, colorize_nlabels=colorize_nlabels,
                         monitor=monitor, kl_weight=kl_weight, remap=remap,
                         metadata=metadata)

        self.num_seg_classes = num_seg_classes
        self.lambda_cons = lambda_cons
        self.num_tasks = 2  # [recon, seg]

    
        _, decoder_module = self.get_encoder_decoder_module()
        seg_dec_params = dict(seg_decoder_params) if seg_decoder_params else dict(ddconfig)
        seg_dec_params['out_ch'] = num_seg_classes
        self.seg_decoder = decoder_module(**seg_dec_params)

        # Seg loss
        seg_loss_config = seg_loss_config or {}
        self.seg_loss_fn = SegLoss(num_classes=num_seg_classes, **seg_loss_config)

        self.gradnorm_alpha = gradnorm_alpha
        self.gradnorm_lr = gradnorm_lr
        self.task_weights = nn.Parameter(
            torch.tensor([float(lambda_rec), float(lambda_seg)]))
        self.register_buffer('initial_losses', torch.ones(self.num_tasks))
        self.register_buffer('initial_losses_set', torch.tensor(False))

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.automatic_optimization = False

    def get_input(self, batch):
        xs = super().get_input(batch)
        if 'mask' in batch:
            mask = batch['mask']
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            xs['mask'] = mask.float().to(self.device)
        return xs

    def forward(self, input):
        feature = self.encode(input)

        if self.gt_key == self.image_key:
            x = input[self.image_key]
        else:
            x = feature[self.gt_key]

        cropped_mask = feature.get('cropped_mask', None)
        skipfeatures = feature.get('skipfeatures', None)
        z = feature['outputs']

        if self.use_quant_conv:
            z = self.quant_conv(z)

        rec = self.decode(z, skipfeatures=skipfeatures)

        if rec.shape[1] == 1:
            rec = torch.cat([rec] * 3, dim=1)

        seg_logits = self.seg_decoder(z, skipfeatures=skipfeatures)
        out = {
            'outputs': rec,
            'seg_logits': seg_logits,
            'skipfeatures': skipfeatures,
            'shared_z': z,      
        }
        return out, x, cropped_mask

    def training_step(self, batch, batch_idx):
        if self.global_step == 0:
            self.logger.experiment.define_metric("*", step_metric="trainer/global_step")
        batch = self.get_input(batch)
        batch['image_key'] = self.image_key
        out, x, cropped_mask = self(batch)
        rec_dict = {'outputs': out['outputs']}
        qloss = torch.zeros(len(x), 1).to(self.device)


        rec_loss, log_dict = self.loss(qloss, x, rec_dict, 0, self.global_step,
                                       last_layer=self.get_last_layer(), split="train")
        log_dict['train/psnr'] = self.psnr(rec_dict["outputs"], x)

        seg_loss = torch.tensor(0.0, device=self.device)
        has_seg = cropped_mask is not None
        if has_seg:
            target = cropped_mask.squeeze(1).long()
            seg_loss, seg_log = self.seg_loss_fn(out['seg_logits'], target)
            for k, v in seg_log.items():
                log_dict[f'train/seg_{k}'] = v

        cons_loss = torch.tensor(0.0, device=self.device)
        if hasattr(self.decoder, 'last_attn') and hasattr(self.seg_decoder, 'last_attn'):
            for a_rec, a_seg in zip(self.decoder.last_attn, self.seg_decoder.last_attn):
                cons_loss = cons_loss + F.l1_loss(a_rec, a_seg)
            cons_loss = cons_loss / 3.0

        task_losses = torch.stack([rec_loss.mean(), seg_loss.mean()])


        if self.global_step % 100 == 0 and has_seg:
            g_rec = self._flatten_grad(self.encoder, task_losses[0], retain_graph=True)
            g_seg = self._flatten_grad(self.encoder, task_losses[1], retain_graph=True)
            nr = g_rec.norm(p=2).clamp(min=1e-8)
            ns = g_seg.norm(p=2).clamp(min=1e-8)
            log_dict['grad/cosine_sim']     = ((g_rec @ g_seg) / (nr * ns)).item()
            log_dict['grad/norm_ratio']     = (nr / ns).item()
            log_dict['grad/conflict_ratio'] = ((g_rec * g_seg < 0).float().mean()).item()

      
      
        if has_seg and not bool(self.initial_losses_set):
            self.initial_losses = task_losses.detach().clamp(min=1e-8)
            self.initial_losses_set = torch.tensor(True, device=self.device)

        do_combo = has_seg and bool(self.initial_losses_set)

        gradnorm_loss = torch.tensor(0.0, device=self.device)
        norms = None
        inv_rate = None

        if do_combo:

            shared_z = out['shared_z']
            base_norms = []
            for i in range(self.num_tasks):
                gi = torch.autograd.grad(task_losses[i], shared_z, retain_graph=True)[0]
                base_norms.append(torch.norm(gi).detach())
            base_norms = torch.stack(base_norms)
            norms = self.task_weights * base_norms  

            loss_ratios = task_losses.detach() / self.initial_losses
            inv_rate = loss_ratios / loss_ratios.mean()
            target = (norms.mean().detach() * inv_rate ** self.gradnorm_alpha).detach()

            gradnorm_loss = torch.abs(norms - target).sum()
            self.task_weights.grad = torch.autograd.grad(gradnorm_loss, self.task_weights)[0]


            w_rec_cur, w_seg_cur = self.task_weights.detach()


            enc_params = [p for p in self.encoder.parameters() if p.requires_grad]
            theta_t = [p.data.clone() for p in enc_params]
            params_before = torch.cat([p.flatten() for p in theta_t])

 
            self.opt_enc_recon.zero_grad()
            self.opt_dec_recon.zero_grad()
            self.manual_backward(w_rec_cur * rec_loss, retain_graph=True)
            self.opt_enc_recon.step()
            self.opt_dec_recon.step()
            delta_rec = [p.data.clone() - t0 for p, t0 in zip(enc_params, theta_t)]

        
            with torch.no_grad():
                for p, t0 in zip(enc_params, theta_t):
                    p.data.copy_(t0)


            self.opt_enc_seg.zero_grad()
            self.opt_dec_seg.zero_grad()
            self.manual_backward(w_seg_cur * seg_loss, retain_graph=True)
            self.opt_enc_seg.step()
            self.opt_dec_seg.step()
            delta_seg = [p.data.clone() - t0 for p, t0 in zip(enc_params, theta_t)]

            # θ_{t+1} = θ_t + Δrec + Δseg
            with torch.no_grad():
                for p, t0, dr, ds in zip(enc_params, theta_t, delta_rec, delta_seg):
                    p.data.copy_(t0 + dr + ds)


            self.opt_gradnorm.step()
            with torch.no_grad():
                self.task_weights.data.clamp_(min=1e-3)
                self.task_weights.data.mul_(
                    self.num_tasks / self.task_weights.data.sum())

            if self.global_step % 100 == 0:
                params_after = torch.cat([p.data.flatten() for p in enc_params])
                delta = params_after - params_before
                dn = delta.norm(p=2).clamp(min=1e-8)
                log_dict['update/cos_delta_rec'] = ((delta @ g_rec) / (dn * nr)).item()
                log_dict['update/cos_delta_seg'] = ((delta @ g_seg) / (dn * ns)).item()
        else:
 
            self.opt_enc_recon.zero_grad()
            self.opt_dec_recon.zero_grad()
            self.manual_backward(self.task_weights[0].detach() * rec_loss)
            self.opt_enc_recon.step()
            self.opt_dec_recon.step()


        discloss, log_dict_d = self.loss(qloss, x, rec_dict, 1, self.global_step,
                                         last_layer=self.get_last_layer(), split="train")
        self.opt_disc.zero_grad()
        self.manual_backward(discloss)
        self.opt_disc.step()


        if has_seg:
            rel_rec = (rec_loss.detach().mean() / self.initial_losses[0]).item()
            rel_seg = (seg_loss.detach().mean() / self.initial_losses[1]).item()
            log_dict['progress/relative_rec'] = rel_rec
            log_dict['progress/relative_seg'] = rel_seg
            log_dict['progress/balance']      = rel_rec / (rel_seg + 1e-8)

        # ── Logging ──────────────────────────────────────────
        log_dict['train/seg_loss']       = seg_loss.detach()
        log_dict['train/rec_loss_total'] = rec_loss.detach()
        log_dict['train/total_loss']     = (rec_loss + seg_loss).detach()
        log_dict['gradnorm/w_rec'] = self.task_weights[0].detach()
        log_dict['gradnorm/w_seg'] = self.task_weights[1].detach()
        if do_combo:
            log_dict['gradnorm/loss']        = gradnorm_loss.detach()
            log_dict['gradnorm/Gnorm_rec']   = norms[0].detach()
            log_dict['gradnorm/Gnorm_seg']   = norms[1].detach()
            log_dict['gradnorm/invrate_rec'] = inv_rate[0].detach()
            log_dict['gradnorm/invrate_seg'] = inv_rate[1].detach()
        log_dict.update(log_dict_d)


        if self.global_step % 100 == 0:
            lr = self.learning_rate
            for name, p in self.encoder.named_parameters():
                if p.requires_grad and 'weight' in name:
                    state_recon = self.opt_enc_recon.state.get(p, {})
                    state_seg   = self.opt_enc_seg.state.get(p, {})
                    G_recon = state_recon.get('exp_avg_sq', None)
                    G_seg   = state_seg.get('exp_avg_sq', None)
                    if G_recon is not None and G_seg is not None:
                        log_dict['adatask/G_recon']     = G_recon.mean()
                        log_dict['adatask/G_seg']       = G_seg.mean()
                        log_dict['adatask/effLR_recon'] = lr / G_recon.mean().sqrt()
                        log_dict['adatask/effLR_seg']   = lr / G_seg.mean().sqrt()
                        log_dict['adatask/G_ratio']     = G_recon.mean() / G_seg.mean()
                    break

        if self.global_step % 100 == 0:
            wandb.log(
                {k: v.item() if hasattr(v, 'item') else v for k, v in log_dict.items()},
                step=self.global_step,
                commit=True
            )
            csv_path = os.path.join(self.logger.save_dir, 'train_metrics.csv')
            row = {'global_step': self.global_step}
            row.update({k: v.item() if hasattr(v, 'item') else v for k, v in log_dict.items()})
            write_header = not os.path.exists(csv_path)
            with open(csv_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
        self.print_loss(log_dict)

    def _flatten_grad(self, model, loss, retain_graph=True):
        params = [p for p in model.parameters() if p.requires_grad]
        grads = torch.autograd.grad(
            loss, params,
            retain_graph=retain_graph,
            create_graph=False,
            allow_unused=True,
        )
        return torch.cat([
            g.detach().flatten() if g is not None
            else torch.zeros_like(p).flatten()
            for g, p in zip(grads, params)
        ])

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        batch = self.get_input(batch)
        batch['image_key'] = self.image_key
        out, x, cropped_mask = self(batch)
        rec_dict = {'outputs': out['outputs']}
        qloss = torch.zeros(len(x), 1).to(self.device)

        rec_loss, log_dict = self.loss(qloss, x, rec_dict, 0, self.global_step,
                                       last_layer=self.get_last_layer(), split="val")
        discloss, log_dict_d = self.loss(qloss, x, rec_dict, 1, self.global_step,
                                         last_layer=self.get_last_layer(), split="val")
        log_dict['val/psnr'] = self.psnr(rec_dict["outputs"], x)

        seg_loss = torch.tensor(0.0, device=self.device)
        if cropped_mask is not None:
            target = cropped_mask.squeeze(1).long()
            seg_loss, seg_log = self.seg_loss_fn(out['seg_logits'], target)
            for k, v in seg_log.items():
                log_dict[f'val/seg_{k}'] = v
        log_dict['val/seg_loss'] = seg_loss.detach()
        log_dict['val/rec_loss_total'] = rec_loss.detach()
        log_dict['val/total_loss'] = (rec_loss + seg_loss).detach()
        log_dict['val/eval_loss'] = (rec_loss + seg_loss).detach()

        self.log(self.monitor, log_dict[self.monitor],
                 prog_bar=True, logger=True, on_step=False, on_epoch=True, sync_dist=True)
        log_dict_wo = {k: v for k, v in log_dict.items() if k != self.monitor}
        self.log_dict(log_dict_wo, prog_bar=False, logger=True, on_step=False, on_epoch=True)
        self.log_dict(log_dict_d, prog_bar=False, logger=True, on_step=False, on_epoch=True)
        self.print_loss(log_dict)

    def configure_optimizers(self):
        lr = self.learning_rate


        self.opt_enc_recon = torch.optim.Adam(
            self.encoder.parameters(), lr=lr, betas=(0.5, 0.9))
        self.opt_enc_seg = torch.optim.Adam(
            self.encoder.parameters(), lr=lr, betas=(0.5, 0.9))


        self.opt_dec_recon = torch.optim.Adam(
            self.decoder.parameters(), lr=lr, betas=(0.5, 0.9))
        self.opt_dec_seg = torch.optim.Adam(
            self.seg_decoder.parameters(), lr=lr, betas=(0.5, 0.9))

        self.opt_disc = torch.optim.Adam(
            self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))


        self.opt_gradnorm = torch.optim.Adam([self.task_weights], lr=self.gradnorm_lr)

        return [self.opt_enc_recon, self.opt_enc_seg,
                self.opt_dec_recon, self.opt_dec_seg,
                self.opt_disc, self.opt_gradnorm], []

    def _colorize_mask(self, mask):
        palette = torch.tensor([
            [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255],
            [255, 255, 0], [255, 0, 255], [0, 255, 255], [255, 255, 255],
        ], dtype=torch.float32, device=mask.device) / 255.0
        idx = mask.clamp(0, palette.size(0) - 1).long()
        rgb = palette[idx]
        return rgb.permute(0, 3, 1, 2)

    @torch.no_grad()
    def log_images(self, batch, **kwargs):
        log = dict()
        batch = self.get_input(batch)
        batch['image_key'] = self.image_key
        x = batch[self.image_key].to(self.device)

        if 'p0' in kwargs and 'zoom_size' in kwargs:
            h = self.encoder(batch, p0=kwargs['p0'], zoom_size=kwargs['zoom_size'])
        else:
            h = self.encoder(batch)

        if self.use_quant_conv:
            h['outputs'] = self.quant_conv(h['outputs'])

        skipfeatures = h.get('skipfeatures', None)
        x_rec = self.decode(h['outputs'], skipfeatures=skipfeatures)
        if x_rec.shape[1] == 1:
            x_rec = torch.cat([x_rec] * 3, dim=1)
        seg_logits = self.seg_decoder(h['outputs'], skipfeatures=skipfeatures)
        seg_pred = seg_logits.argmax(dim=1)
        input_resolution = x_rec.shape[-1]
        if hasattr(self.decoder, 'last_attn'):
            for i, attn in enumerate(self.decoder.last_attn):
                attn_vis = attn.repeat(1, 3, 1, 1)
                attn_vis = F.interpolate(attn_vis, size=input_resolution, mode='bilinear', align_corners=False)
                log[f"rec_attn{i}"] = attn_vis

        if hasattr(self.seg_decoder, 'last_attn'):
            for i, attn in enumerate(self.seg_decoder.last_attn):
                attn_vis = attn.repeat(1, 3, 1, 1)
                attn_vis = F.interpolate(attn_vis, size=input_resolution, mode='bilinear', align_corners=False)
                log[f"seg_attn{i}"] = attn_vis

        for k, v in batch.items():
            if k in self.metadata['encoder_params']['params']['cond_list']:
                log[k] = v

        log["inputs"] = torch.cat((x[:, 1:2],) * 3, dim=1)
        if self.gt_key in h.keys():
            crop_ct = h[self.gt_key]
            log[self.gt_key] = torch.cat((crop_ct[:, 1:2],) * 3, dim=1)
        log["reconstructions"] = torch.cat((x_rec[:, 1:2].clone(),) * 3, dim=1)

        if 'cropped_mask' in h:
            gt_m = h['cropped_mask'].squeeze(1).long()
            log["seg_gt"] = self._colorize_mask(gt_m)
            log["seg_pred"] = self._colorize_mask(seg_pred)

        if kwargs.get('return_raw_seg', False) and 'cropped_mask' in h:
            gt_m = h['cropped_mask'].squeeze(1).long()
            log["seg_gt_raw"] = gt_m
            log["seg_pred_raw"] = seg_pred

        for k, v in log.items():
            if k.endswith('_raw'):
                continue
            if v.shape[-1] != input_resolution:
                log[k] = Resize(input_resolution)(v)
        return log