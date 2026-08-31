import re
import math
import h5py
import torch
import imageio
import numpy as np
from torch.utils.data import Dataset
from importlib import import_module
from x2ct_nerf.preprocessing.X2CT_transform_3d import (
    List_Compose, Limit_Min_Max_Threshold, Normalization, ToTensor
)


class HosiMultiInputWithMask(Dataset):


    CT_SLICE_ROOT  = "/data1/upperairway_hosi/UpperAirway-HDF5-72_ct72_CTSlice"
    SEG_SLICE_ROOT = "/data1/upperairway_hosi/crop_seg_slice"
    XRAY_ROOT      = "/data1/upperairway_hosi/UpperAirway-HDF5-72_xray72"

    def __init__(self, paths, opt: dict, size=None, labels=None, num_ctslice_per_item=1):
        assert num_ctslice_per_item in [1, 3]

        self.opt                 = opt
        self.ct_size             = opt['ct_size']     # 72
        self.xray_size           = opt['xray_size']   # 72
        self.input_types         = opt['input_type']
        self.num_ctslice_per_item = num_ctslice_per_item
        self.num_seg_classes     = opt.get('num_seg_classes', 6)

        self.CT_MIN_MAX   = opt['CT_MIN_MAX']
        self.XRAY_MIN_MAX = opt['XRAY_MIN_MAX']

        self.labels = dict() if labels is None else labels
        self.labels['file_path_'] = paths
        self._length = len(paths)

        self.mapping_camera_type2pose = {
            "PA":      torch.tensor([0, 0]),
            "Lateral": torch.tensor([math.pi / 2, math.pi / 2]),
        }
        self._set_preprocessing()

    def __len__(self):
        return self._length

    def _set_preprocessing(self):
        self.dict_preprocessing = {}
        ct_augment_list   = self.opt.get('ct_augment_list', [])
        xray_augment_list = self.opt.get('xray_augment_list', ['normalization'])

        for input_type in self.input_types:
            augment_list = []
            if input_type in ['ct', 'ctslice']:
                if 'min_max_th' in ct_augment_list:
                    augment_list.append((Limit_Min_Max_Threshold(self.CT_MIN_MAX[0], self.CT_MIN_MAX[1]),))
                if 'normalization' in ct_augment_list:
                    augment_list.append((Normalization(self.CT_MIN_MAX[0], self.CT_MIN_MAX[1]),))
            elif input_type in ['PA', 'Lateral']:
                if 'normalization' in xray_augment_list:
                    augment_list.append((Normalization(self.XRAY_MIN_MAX[0], self.XRAY_MIN_MAX[1]),))
            augment_list.append((ToTensor(),))
            self.dict_preprocessing[input_type] = List_Compose(augment_list)


    def _load_h5(self, path, key):
        with h5py.File(path, 'r') as f:
            return np.asarray(f[key])

    def _load_png(self, path):
        return np.asarray(imageio.imread(path))


    def _get_ctslice(self, ct_path):
        if self.num_ctslice_per_item == 1:
            img = self._load_h5(ct_path, 'ct')          # (H, W)
            img = np.stack([img, img, img], axis=-1)    # (H, W, 3)
        else:
            curr_id = ct_path.split("_")[-1].split(".")[0]  # "036"
            start_i = int(curr_id) - (self.num_ctslice_per_item - 1) // 2
            imgs = []
            for d in range(self.num_ctslice_per_item):
                idx = start_i + d
                idx = max(0, min(idx, self.ct_size - 1))
                path_i = ct_path.replace(f"_{curr_id}.h5", f"_{idx:03d}.h5")
                imgs.append(self._load_h5(path_i, 'ct'))
            img = np.stack(imgs, axis=-1)               # (H, W, 3)
        return img


    def _get_mask_path(self, ct_path):
        parts     = ct_path.split("/")
        patient   = parts[-3]           # P001_img
        slice_file = parts[-1]          # axial_000.h5
        return f"{self.SEG_SLICE_ROOT}/{patient}/{slice_file}"

    def _get_mask(self, ct_path):
        mask_path = self._get_mask_path(ct_path)
        mask = self._load_h5(mask_path, 'seg')  # (H, W) int
        return mask.astype(np.int64)


    def _get_xray_path(self, ct_path, input_type):
        parts   = ct_path.split("/")
        patient = parts[-3]             # P001_img
        suffix  = "xray1" if input_type == "PA" else "xray2"
        return f"{self.XRAY_ROOT}/{patient}_{suffix}.png"

    def _apply_xray_transform(self, img, input_type):
        if input_type == "PA":
            img = np.fliplr(img)
        elif input_type == "Lateral":
            img = np.transpose(img, (1, 0))
            img = np.flipud(img)
        return img


    def __getitem__(self, i):
        example     = {}
        ct_path     = self.labels['file_path_'][i]

        for idx, input_type in enumerate(self.input_types):
            if idx == 0:  
                img = self._get_ctslice(ct_path)
                example[input_type] = self.dict_preprocessing[input_type](img)

            elif input_type in ['PA', 'Lateral']:
                xray_path = self._get_xray_path(ct_path, input_type)
                img       = self._load_png(xray_path)
                img       = self._apply_xray_transform(img, input_type)
                img       = np.stack([img, img, img], axis=-1) 
                example[input_type]              = self.dict_preprocessing[input_type](img)
                example[f"{input_type}_cam"]     = self.mapping_camera_type2pose[input_type]

   
        mask = self._get_mask(ct_path)                
        example['mask'] = torch.from_numpy(mask).long()  

        for k in self.labels:
            example[k] = self.labels[k][i]

        return example


class LIDCBase(Dataset):
    def __init__(self):
        super().__init__()
        self.data = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class HosiTrain(LIDCBase):
    def __init__(self, size, training_images_list_file, dataset_class, opt):
        super().__init__()
        with open(training_images_list_file, 'r') as f:
            paths = f.read().splitlines()
        num_ctslice_per_item = opt.get('num_ctslice_per_item', 1)
        self.data = HosiMultiInputWithMask(
            paths=paths, opt=opt, size=size,
            num_ctslice_per_item=num_ctslice_per_item
        )


class HosiTest(LIDCBase):
    def __init__(self, size, test_images_list_file, dataset_class, opt):
        super().__init__()
        with open(test_images_list_file, 'r') as f:
            print(test_images_list_file)
            paths = f.read().splitlines()
        num_ctslice_per_item = opt.get('num_ctslice_per_item', 1)
        self.data = HosiMultiInputWithMask(
            paths=paths, opt=opt, size=size,
            num_ctslice_per_item=num_ctslice_per_item
        )