# image_hiding_rdsformer
Official PyTorch implementation of "High-capacity Image Hiding using Reversible Decomposition and a Self-attention Network" (RDSFormer).

## Training

Both training scripts use only DIV2K. Place the training images in `data/DIV2K/DIV2K_train_HR/` and the validation images in `data/DIV2K/DIV2K_valid_HR/`.

Run either command from the project root.

```bash
python train_single.py
python train_multiple.py
```

Configure training in the `Args` class in [config.py](config.py).

| Training mode | Secret images per cover | Cover images per batch |
| --- | --- | --- |
| Single-image hiding | Always 1 | `single_batch_size` |
| Multi-image hiding | `num_secret` (default 4) | `multi_batch_size` |

With the default multi-image settings, each training and validation batch contains 4 cover images and 16 secret images, for a total of 20 images. The `image_size_train` setting controls the crop size for both training and validation. The default is 256 × 256 pixels.

## Pretrained weights

**Google Drive** — Download link as https://drive.google.com/drive/folders/1AhP_dp1O5GA3KBmDCDtcxt_N8-jWATDt?usp=drive_link.

Download the weights for the task you want to test. Create a `checkpoints/` directory in the project root, next to `config.py`, and place the downloaded files in the matching subdirectories.

```text
checkpoints/
├── single/
│   └── RDSFormer_single.pth
└── multiple_4/
    └── RDSFormer_multiple_4.pth
```

If a downloaded file is named `yes.pt`, rename it to the filename shown for its task. The test scripts use these paths by default. You only need the weights for the task you plan to run.

## Testing

| Task | Command | Default input | Default output |
| --- | --- | --- | --- |
| One secret per cover | `python test_single.py` | `data/cover/` and `data/secret/` | `results/single/` |
| Four secrets per cover | `python test_multiple.py` | `data/COCO/val2017/` | `results/multiple_4/` |

Both scripts accept `--data-dir`, `--checkpoint`, and `--output-dir`.

- For **single-image testing**, set `--data-dir` to the parent directory of `cover/` and `secret/`. The two directories must contain the same number of images. The script sorts each set by relative path and pairs the images in order.
- For **multi-image testing**, set `--data-dir` to the directory containing the images. The script sorts filenames in natural order and divides the images into groups. The first image in each group is the cover, and the rest are secret images. The script skips any incomplete final group.

