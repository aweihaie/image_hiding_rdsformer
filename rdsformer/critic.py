import numpy as np
from skimage.metrics import peak_signal_noise_ratio,structural_similarity
import torch
import torch.nn.functional as F


@torch.inference_mode()
def calculate_metrics_torch(img1, img2):

    if img1.shape != img2.shape or img1.ndim != 4 or img1.shape[1] != 3:
        raise ValueError("Expected matching RGB batches with shape [B, 3, H, W]")
    if img1.shape[0] == 0 or min(img1.shape[-2:]) < 7:
        raise ValueError("SSIM requires a nonempty batch of images at least 7x7")
    reference = img1.to(dtype=torch.float64)
    estimate = img2.to(dtype=torch.float64)
    mse = (reference - estimate).square().mean()
    psnr = -10.0 * torch.log10(mse)  # Exactly matching images give +inf.

    moments = torch.cat(
        (reference, estimate, reference.square(), estimate.square(), reference * estimate),
        dim=1,
    )
    moments = F.avg_pool2d(moments, kernel_size=(7, 1), stride=1)
    moments = F.avg_pool2d(moments, kernel_size=(1, 7), stride=1)
    ux, uy, uxx, uyy, uxy = moments.chunk(5, dim=1)
    covariance_scale = 49.0 / 48.0
    vx = covariance_scale * (uxx - ux.square())
    vy = covariance_scale * (uyy - uy.square())
    vxy = covariance_scale * (uxy - ux * uy)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * ux * uy + c1) * (2 * vxy + c2)) / (
        (ux.square() + uy.square() + c1) * (vx + vy + c2)
    )
    return torch.stack((psnr, ssim_map.mean()))


def calculate_ssim_skimage(img1, img2):

    img_1 = np.array(img1).astype(np.float64)
    img_2 = np.array(img2).astype(np.float64)
    ssim_score=[]
    for (i,j) in zip(img_1,img_2):
        ssim_score.append(structural_similarity(i, j, channel_axis=0,data_range=1))
    return np.mean(ssim_score)


def calculate_psnr_skimage(img1, img2):

    img_1 = (np.array(img1).astype(np.float64)*255).astype(np.float64)
    img_2 = (np.array(img2).astype(np.float64)*255).astype(np.float64)
    img1_y = rgb2ycbcr(img_1.transpose(0,2,3,1))
    img2_y = rgb2ycbcr(img_2.transpose(0,2,3,1))
    return peak_signal_noise_ratio(img1_y, img2_y,data_range=255)


def calculate_rmse(img1, img2):
    test1 = np.array(img1).astype(np.float64)*255
    test2 = np.array(img2).astype(np.float64)*255
    rmse = np.sqrt(np.mean((test1-test2)**2))
    return rmse


def calculate_mae(img1, img2):
    test1 = np.array(img1).astype(np.float64)*255
    test2 = np.array(img2).astype(np.float64)*255
    mae = np.mean(np.abs(test1-test2))
    return mae


def rgb2ycbcr(img, only_y=True):
    '''same as matlab rgb2ycbcr
    only_y: only return Y channel
    Input:
        uint8, [0, 255]
        float, [0, 1]
    '''
    in_img_type = img.dtype
    img.astype(np.float32)
    if in_img_type != np.uint8:
        img *= 255.
    # convert
    if only_y:
        rlt = np.dot(img, [65.481, 128.553, 24.966]) / 255.0 + 16.0
    else:
        rlt = np.matmul(img, [[65.481, -37.797, 112.0], [128.553, -74.203, -93.786],
                              [24.966, 112.0, -18.214]]) / 255.0 + [16, 128, 128]
    if in_img_type == np.uint8:
        rlt = rlt.round()
    else:
        rlt /= 255.
    return rlt.astype(in_img_type)
