#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from PIL import Image
import torchvision.transforms as transforms
import math
import numpy as np
import imageio.v2 as imageio
import cv2


def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

def psnr(img1, img2):
    mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def load_image(path):
    image=Image.open(path)
    loader=transforms.Compose([transforms.ToTensor()])
    image=loader(image).unsqueeze(0)
    return image.to('cuda', torch.float)

def image_loader(image_path: str, resize_size: int):
    img = imageio.imread(image_path, pilmode="RGB").astype(np.float32) / 255.0  # (H, W, 3), RGB, float32
    print("style_image.shape:", img.shape)

    h, w = img.shape[:2]
    long_side = max(h, w)

    if long_side == resize_size:
        resized_img = img
    else:
        scale = resize_size / float(long_side)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized_img = cv2.resize(img, (new_w, new_h), interpolation=interp)

    # (H,W,C)->(1,C,H,W)
    tensor = torch.from_numpy(resized_img).permute(2, 0, 1).unsqueeze(0).contiguous()
    tensor = tensor.to(dtype=torch.float32).cuda()
    print("style_tensor.shape:", tensor.shape)
    return tensor

def bcwh_to_bwhc(data):
    return torch.permute(data, (0, 2, 3, 1))

def bwhc_to_bcwh(data):
    return torch.permute(data, (0, 3, 1, 2))

def normalize_depth(depth):
    return (depth-depth.min())/(depth.max()-depth.min())

def adaptive_unfold_stride(img_tensor, patch_size=224):
    _, _, H, W = img_tensor.shape

    if H % patch_size == 0:
        stride_h = patch_size
    else:
        num_blocks_h = math.ceil(H / patch_size)
        stride_h = math.floor((H - patch_size) / (num_blocks_h - 1))

    if W % patch_size == 0:
        stride_w = patch_size
    else:
        num_blocks_w = math.ceil(W / patch_size)
        stride_w = math.floor((W - patch_size) / (num_blocks_w - 1))
    
    return stride_h, stride_w

# region color_match
def match_colors_for_image_set(image_set, style_img):
    """
    image_set: [N, H, W, 3]
    style_img: [H, W, 3]
    """
    sh = image_set.shape
    image_set = image_set.view(-1, 3)
    style_img = style_img.view(-1, 3).to(image_set.device)

    mu_c = image_set.mean(0, keepdim=True)
    mu_s = style_img.mean(0, keepdim=True)

    cov_c = torch.matmul((image_set - mu_c).transpose(1, 0), image_set - mu_c) / float(image_set.size(0))
    cov_s = torch.matmul((style_img - mu_s).transpose(1, 0), style_img - mu_s) / float(style_img.size(0))

    u_c, sig_c, _ = torch.svd(cov_c)
    u_s, sig_s, _ = torch.svd(cov_s)

    u_c_i = u_c.transpose(1, 0)
    u_s_i = u_s.transpose(1, 0)

    scl_c = torch.diag(1.0 / torch.sqrt(torch.clamp(sig_c, 1e-8, 1e8)))
    scl_s = torch.diag(torch.sqrt(torch.clamp(sig_s, 1e-8, 1e8)))

    tmp_mat = u_s @ scl_s @ u_s_i @ u_c @ scl_c @ u_c_i
    tmp_vec = mu_s.view(1, 3) - mu_c.view(1, 3) @ tmp_mat.T

    image_set = image_set @ tmp_mat.T + tmp_vec.view(1, 3)
    image_set = image_set.contiguous().clamp_(0.0, 1.0).view(sh)

    color_tf = torch.eye(4).float().to(tmp_mat.device)
    color_tf[:3, :3] = tmp_mat
    color_tf[:3, 3:4] = tmp_vec.T
    return image_set, color_tf
# endregion
