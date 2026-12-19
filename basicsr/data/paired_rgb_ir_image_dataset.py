from os import path as osp

from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.data_util import (
    paired_paths_from_folder,
    paired_paths_from_lmdb,
    paired_paths_from_meta_info_file,
)
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor
from basicsr.utils.matlab_functions import bgr2ycbcr
from basicsr.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class PairedRGBIRImageDataset(data.Dataset):
    """Paired dataset for IR SR with aligned RGB guidance."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']

        self.mean = opt.get('mean', None)
        self.std = opt.get('std', None)
        self.rgb_mean = opt.get('rgb_mean', None)
        self.rgb_std = opt.get('rgb_std', None)

        self.gt_folder = opt['dataroot_gt']
        self.lq_folder = opt['dataroot_lq']
        self.rgb_folder = opt['dataroot_rgb']
        self.filename_tmpl = opt.get('filename_tmpl', '{}')
        self.rgb_filename_tmpl = opt.get('rgb_filename_tmpl', '{}')
        self.rgb_ext = opt.get('rgb_ext', None)

        if self.io_backend_opt['type'] == 'lmdb':
            raise NotImplementedError(
                'PairedRGBIRImageDataset currently supports disk folders only.')
        elif self.opt.get('meta_info_file') is not None:
            self.paths = paired_paths_from_meta_info_file(
                [self.lq_folder, self.gt_folder],
                ['lq', 'gt'],
                self.opt['meta_info_file'],
                self.filename_tmpl
            )
        else:
            self.paths = paired_paths_from_folder(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl)

        for path_dict in self.paths:
            lq_name = osp.basename(path_dict['lq_path'])
            gt_name = osp.basename(path_dict['gt_path'])

            stem_lq, ext_lq = osp.splitext(lq_name)
            stem_gt, _ = osp.splitext(gt_name)

            if self.filename_tmpl != '{}':
                expected_suffix = self.filename_tmpl.format('')
                if expected_suffix and stem_lq.endswith(expected_suffix):
                    stem_rgb = stem_lq[:-len(expected_suffix)]
                else:
                    stem_rgb = stem_gt
            else:
                stem_rgb = stem_gt

            path_dict['rgb_path'] = self._resolve_rgb_path(stem_rgb, ext_lq)

    def _resolve_rgb_path(self, stem_rgb, fallback_ext):
        rgb_base = self.rgb_filename_tmpl.format(stem_rgb)
        candidate_exts = []
        if self.rgb_ext is not None:
            candidate_exts.append(self.rgb_ext)
        candidate_exts.extend([fallback_ext, '.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'])

        seen = set()
        for ext in candidate_exts:
            if not ext:
                continue
            if not ext.startswith('.'):
                ext = f'.{ext}'
            if ext in seen:
                continue
            seen.add(ext)
            rgb_path = osp.join(self.rgb_folder, f'{rgb_base}{ext}')
            if osp.exists(rgb_path):
                return rgb_path

        raise FileNotFoundError(
            f'Cannot find RGB guidance image for "{stem_rgb}" in {self.rgb_folder}')

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']

        gt_path = self.paths[index]['gt_path']
        lq_path = self.paths[index]['lq_path']
        rgb_path = self.paths[index]['rgb_path']

        img_gt = imfrombytes(
            self.file_client.get(gt_path, 'gt'), float32=True)
        img_lq = imfrombytes(
            self.file_client.get(lq_path, 'lq'), float32=True)
        img_rgb = imfrombytes(
            self.file_client.get(rgb_path, 'rgb'), float32=True)

        if img_rgb.shape[:2] != img_lq.shape[:2]:
            raise ValueError(
                f'RGB/LQ size mismatch: rgb={img_rgb.shape[:2]}, lq={img_lq.shape[:2]}, path={rgb_path}')

        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            img_gt, lq_list = paired_random_crop(
                img_gt, [img_lq, img_rgb], gt_size, scale, gt_path)
            img_lq, img_rgb = lq_list
            img_gt, img_lq, img_rgb = augment(
                [img_gt, img_lq, img_rgb],
                self.opt['use_hflip'],
                self.opt['use_rot']
            )

        if 'color' in self.opt and self.opt['color'] == 'y':
            img_gt = bgr2ycbcr(img_gt, y_only=True)[..., None]
            img_lq = bgr2ycbcr(img_lq, y_only=True)[..., None]

        if self.opt['phase'] != 'train':
            img_gt = img_gt[0:img_lq.shape[0] * scale,
                            0:img_lq.shape[1] * scale, :]

        img_gt, img_lq, img_rgb = img2tensor(
            [img_gt, img_lq, img_rgb], bgr2rgb=True, float32=True)

        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        if self.rgb_mean is not None or self.rgb_std is not None:
            normalize(img_rgb, self.rgb_mean, self.rgb_std, inplace=True)

        return {
            'lq': img_lq,
            'rgb': img_rgb,
            'gt': img_gt,
            'lq_path': lq_path,
            'rgb_path': rgb_path,
            'gt_path': gt_path
        }

    def __len__(self):
        return len(self.paths)
