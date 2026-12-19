import torch
from torch.nn import functional as F

from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.models.sr_model import SRModel


@MODEL_REGISTRY.register()
class FFTModel(SRModel):

    def test(self):
        use_chop = self.opt['val'].get('use_chop', False)

        if not use_chop:
            if hasattr(self, 'net_g_ema'):
                self.net_g_ema.eval()
                with torch.no_grad():
                    self.output = self.net_g_ema(self.lq)
            else:
                self.net_g.eval()
                with torch.no_grad():
                    self.output = self.net_g(self.lq)
                self.net_g.train()
            return

        assert self.lq.size(0) == 1, "chop 推理目前只支持 batch_size=1"
        _, C, h, w = self.lq.size()

        img_size = self.opt['network_g'].get('img_size', 64)
        scale = self.opt.get('scale', 1)

        pad_h = (img_size - h % img_size) % img_size
        pad_w = (img_size - w % img_size) % img_size

        img = self.lq
        if pad_h > 0:
            img = torch.cat([img, torch.flip(img, [2])], 2)[:, :, :h + pad_h, :]
        if pad_w > 0:
            img = torch.cat([img, torch.flip(img, [3])], 3)[:, :, :, :w + pad_w]

        _, _, H, W = img.size()
        assert H % img_size == 0 and W % img_size == 0

        n_h = H // img_size
        n_w = W // img_size

        if hasattr(self, 'net_g_ema'):
            net = self.net_g_ema
        else:
            net = self.net_g

        net.eval()
        outputs = []

        with torch.no_grad():
            for i in range(n_h):
                for j in range(n_w):
                    top = i * img_size
                    left = j * img_size
                    lq_patch = img[..., top:top + img_size, left:left + img_size]
                    out_patch = net(lq_patch)
                    outputs.append(out_patch)

        out_H = H * scale
        out_W = W * scale
        sr_full = torch.zeros(1, C, out_H, out_W, device=img.device, dtype=outputs[0].dtype)

        idx = 0
        for i in range(n_h):
            for j in range(n_w):
                top = i * img_size * scale
                left = j * img_size * scale
                sr_full[..., top:top + img_size * scale, left:left + img_size * scale] = outputs[idx]
                idx += 1

        self.output = sr_full[..., :h * scale, :w * scale]

        if not hasattr(self, 'net_g_ema'):
            self.net_g.train()

