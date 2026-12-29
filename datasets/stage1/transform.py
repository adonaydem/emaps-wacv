import random
import numpy as np

import torch
import torchvision.transforms.functional as TF


class RandomAffine(object):
    """Random affine transformation of the image keeping center invariant
    """

    def __init__(self, degrees, translate, scale, shear):
        self.degrees = (-degrees, degrees)
        self.translate = translate
        self.scale = scale
        self.shear = (-shear, shear)

    @staticmethod
    def get_params(degrees, translate, scale_ranges, shears, img_size):
        """Get parameters for affine transformation
        Returns:
            sequence: params to be passed to the affine transformation
        """
        angle = random.uniform(degrees[0], degrees[1])
        max_dx = translate[0] * img_size[0]
        max_dy = translate[1] * img_size[1]
        translations = (np.round(random.uniform(-max_dx, max_dx)), np.round(random.uniform(-max_dy, max_dy)))
        scale = random.uniform(scale_ranges[0], scale_ranges[1])
        shear = [random.uniform(shears[0], shears[1]), 0.]
        return angle, translations, scale, shear

    def __call__(self, voxel, image, rgb):
        ret = self.get_params(self.degrees, self.translate, self.scale, self.shear, voxel.shape[-2:])
        voxel = TF.affine(voxel, *ret, fill=0)
        image = TF.affine(image, *ret, fill=0)
        rgb = TF.affine(rgb, *ret, fill=0)
        return voxel, image, rgb, ret


class IdentityAffine:
    def __call__(self, voxel, mask, rgb):
        return voxel, mask, rgb, None


class ToOnehot(object):
    """To oneshot tensor
    Args:
        max_obj_n (float): Maximum number of the objects
    """

    def __init__(self, max_obj_n):
        self.max_obj_n = max_obj_n

    def __call__(self, mask, obj_list):
        new_mask = np.zeros((self.max_obj_n, *mask.shape), np.uint8)
        for i in range(len(obj_list)):
            new_mask[i + 1] = (mask == obj_list[i]).astype(np.uint8)
        new_mask[0] = 1 - np.sum(new_mask, axis=0)
        return torch.from_numpy(new_mask)


class Resize(torch.nn.Module):
    """Resize the input image to the given size.
    """

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, voxel, image):
        voxel = TF.resize(voxel, self.size)
        image = TF.resize(image, self.size)
        return voxel, image

    def forward_one(self, input):
        return TF.resize(input, self.size)
