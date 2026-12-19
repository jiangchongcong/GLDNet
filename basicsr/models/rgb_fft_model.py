from collections import OrderedDict
from os import path as osp

import torch
from tqdm import tqdm

from basicsr.metrics import calculate_metric
from basicsr.models.sr_model import SRModel
from basicsr.utils import imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class RGBFFTModel(SRModel):
    """SR model with dual inputs: IR LQ + aligned RGB guidance."""

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        self.rgb = data['rgb'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq, self.rgb)

        l_total = 0
        loss_dict = OrderedDict()

        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix

        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style

        if self.cri_fft:
            l_fft = self.cri_fft(self.output, self.gt)
            l_total += l_fft
            loss_dict['l_fft'] = l_fft

        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def _forward_net(self, net, lq, rgb):
        return net(lq, rgb)

    def test(self):
        use_chop = self.opt['val'].get('use_chop', False)

        if not use_chop:
            if hasattr(self, 'net_g_ema'):
                self.net_g_ema.eval()
                with torch.no_grad():
                    self.output = self._forward_net(
                        self.net_g_ema, self.lq, self.rgb)
            else:
                self.net_g.eval()
                with torch.no_grad():
                    self.output = self._forward_net(
                        self.net_g, self.lq, self.rgb)
                self.net_g.train()
            return

        assert self.lq.size(0) == 1, 'chop inference currently only supports batch_size=1'
        _, c, h, w = self.lq.size()

        img_size = self.opt['network_g'].get('img_size', 64)
        scale = self.opt.get('scale', 1)

        pad_h = (img_size - h % img_size) % img_size
        pad_w = (img_size - w % img_size) % img_size

        lq = self.lq
        rgb = self.rgb
        if pad_h > 0:
            lq = torch.cat([lq, torch.flip(lq, [2])], 2)[:, :, :h + pad_h, :]
            rgb = torch.cat([rgb, torch.flip(rgb, [2])], 2)[:, :, :h + pad_h, :]
        if pad_w > 0:
            lq = torch.cat([lq, torch.flip(lq, [3])], 3)[:, :, :, :w + pad_w]
            rgb = torch.cat([rgb, torch.flip(rgb, [3])], 3)[:, :, :, :w + pad_w]

        _, _, h_pad, w_pad = lq.size()
        assert h_pad % img_size == 0 and w_pad % img_size == 0

        n_h = h_pad // img_size
        n_w = w_pad // img_size

        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        net.eval()
        outputs = []

        with torch.no_grad():
            for i in range(n_h):
                for j in range(n_w):
                    top = i * img_size
                    left = j * img_size
                    lq_patch = lq[..., top:top + img_size, left:left + img_size]
                    rgb_patch = rgb[..., top:top + img_size, left:left + img_size]
                    out_patch = self._forward_net(net, lq_patch, rgb_patch)
                    outputs.append(out_patch)

        sr_full = torch.zeros(
            1, c, h_pad * scale, w_pad * scale,
            device=lq.device, dtype=outputs[0].dtype)

        idx = 0
        for i in range(n_h):
            for j in range(n_w):
                top = i * img_size * scale
                left = j * img_size * scale
                sr_full[..., top:top + img_size * scale,
                        left:left + img_size * scale] = outputs[idx]
                idx += 1

        self.output = sr_full[..., :h * scale, :w * scale]

        if not hasattr(self, 'net_g_ema'):
            self.net_g.train()

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)

        if with_metrics:
            if not hasattr(self, 'metric_results'):
                self.metric_results = {
                    metric: 0 for metric in self.opt['val']['metrics'].keys()}
            self._initialize_best_metric_results(dataset_name)
            self.metric_results = {
                metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)
            self.test()

            visuals = self.get_current_visuals()
            sr_img = tensor2img([visuals['result']])
            metric_data['img'] = sr_img
            if 'gt' in visuals:
                gt_img = tensor2img([visuals['gt']])
                metric_data['img2'] = gt_img
                del self.gt

            del self.lq
            del self.rgb
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                if self.opt['is_train']:
                    save_img_path = osp.join(
                        self.opt['path']['visualization'], img_name,
                        f'{img_name}_{current_iter}.png')
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_{self.opt["val"]["suffix"]}.png')
                    else:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_{self.opt["name"]}.png')
                imwrite(sr_img, save_img_path)

            if with_metrics:
                for name, opt_ in self.opt['val']['metrics'].items():
                    self.metric_results[name] += calculate_metric(
                        metric_data, opt_)
            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')

        if use_pbar:
            pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)
                self._update_best_metric_result(
                    dataset_name, metric, self.metric_results[metric], current_iter)

            self._log_validation_metric_values(
                current_iter, dataset_name, tb_logger)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        out_dict['rgb'] = self.rgb.detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict
