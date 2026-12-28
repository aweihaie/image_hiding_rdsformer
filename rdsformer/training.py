import os

import numpy as np
import timm.scheduler
import torch
import torch.nn as nn
import torch.optim
from einops import rearrange
from thop import profile

from critic import calculate_metrics_torch
from model import RDSFormerInputOnly


class CharbonnierLoss(nn.Module):
    """Charbonnier loss."""

    def __init__(self):
        super().__init__()
        self.eps = 1e-6

    def forward(self, X, Y):
        diff = torch.add(X, -Y)
        error = torch.sqrt(diff * diff + self.eps)
        loss = torch.mean(error)
        return loss


class RestrictLoss(nn.Module):
    """Restrict loss using L2 loss function"""

    def forward(self, X):
        above = (X - 1).clamp_min(0)
        below = (-X).clamp_min(0)
        high_loss = above.square().sum() / (X > 1).sum().clamp_min(1)
        low_loss = below.square().sum() / (X < 0).sum().clamp_min(1)
        return 0.5 * (high_loss + low_loss)


def split_batch(images, num_secret):
    batch_size, remainder = divmod(images.size(0), num_secret + 1)
    if remainder or not batch_size:
        raise ValueError(f"Expected a multiple of {num_secret + 1} images, got {images.size(0)}")
    cover = images[:batch_size]
    secret = rearrange(images[batch_size:], '(b n) c h w -> b (n c) h w', n=num_secret)
    return cover, secret


@torch.no_grad()
def profile_model(model, size, device):
    for name, network in [('encoder', model.encoder), ('decoder', model.decoder)]:
        example = torch.randn(1, network.input_dim, size, size).to(device)
        macs, params = profile(network, inputs=(example,), verbose=False)
        print(f"THOP {name}: FLOPs={macs * 2:.0f}, params={params:.0f}")
        for module in network.modules():
            module._buffers.pop('total_ops', None)
            module._buffers.pop('total_params', None)


def unpack_batch(batch, num_secret, device):
    if num_secret == 1:
        cover, secret = batch
        return cover.to(device, non_blocking=True), secret.to(device, non_blocking=True)
    return split_batch(batch.to(device, non_blocking=True), num_secret)


def train(args, num_secret):
    from datasets import build_loader

    if args.resume_epoch < 0 or (args.resume_latest and args.resume_epoch):
        raise ValueError("Select either resume_latest or a positive resume_epoch")
    if min(args.val_freq, args.latest_freq, args.save_freq, args.epochs) < 1:
        raise ValueError("Epoch count and validation/checkpoint intervals must be positive")
    train_loader = build_loader(args, num_secret=num_secret, training=True)
    val_loader = build_loader(args, num_secret=num_secret, training=False)
    single = num_secret == 1
    batch_size = args.single_batch_size if single else args.multi_batch_size
    print(f"Training with {num_secret} secrets per cover, {batch_size} covers per batch")

    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    save_path = args.checkpoint_dir(num_secret)
    save_path.mkdir(parents=True, exist_ok=True)
    latest_checkpoint_path = args.latest_path(num_secret)
    log_path = save_path / "train.log"
    print(f"training log: {log_path}")

    model = RDSFormerInputOnly(
        img_resolution=args.image_size_train,
        use_model=args.model_variant,
        output_act=args.output_act,
        num_secret=num_secret,
        clamp_before_decode=not single and args.norm_train == 'clamp',
    ).to(args.device)
    encoder = model.encoder
    decoder = model.decoder

    optim = torch.optim.AdamW(
        [{'params': encoder.parameters()}, {'params': decoder.parameters()}], lr=args.lr
    )
    scheduler = timm.scheduler.CosineLRScheduler(
        optimizer=optim,
        t_initial=args.epochs,
        lr_min=0,
        warmup_t=args.warmup_epochs,
        warmup_lr_init=args.warmup_lr_init,
    )

    start_epoch = 0
    if args.resume_latest or args.resume_epoch:
        model_path = args.load_path(num_secret, resume=True)
        state_dicts = torch.load(model_path, map_location='cpu', weights_only=True)
        if state_dicts.get("num_secret", num_secret) != num_secret:
            raise ValueError(f"Secret count mismatch in {model_path}")
        encoder.load_state_dict(state_dicts['encoder'], strict=not single)
        decoder.load_state_dict(state_dicts['decoder'], strict=not single)
        optim.load_state_dict(state_dicts['opt'])
        if 'scheduler' in state_dicts:
            scheduler.load_state_dict(state_dicts['scheduler'])
        start_epoch = int(state_dicts.get('epoch', args.resume_epoch))
        del state_dicts
        print(f"checkpoint loaded: {model_path}, resuming at epoch {start_epoch}")

    profile_model(model, args.image_size_train, args.device)
    charbonnier = CharbonnierLoss().to(args.device)
    restrict_loss_function = RestrictLoss().to(args.device)
    reveal_weight = 1 if single else 2

    # train
    for i_epoch in range(start_epoch, args.epochs):
        sum_loss = []
        sum_conceal_loss = []
        sum_reveal_loss = []
        sum_intrinsic_loss = []
        scheduler.step(i_epoch)
        model.train()
        for batch in train_loader:
            cover, secret = unpack_batch(batch, num_secret, args.device)
            encode_img, decode_img, cover_lowpass, stego_lowpass = model(cover, secret)
            conceal_loss = charbonnier(cover, encode_img)
            reveal_loss = reveal_weight * charbonnier(secret, decode_img)
            intrinsic_loss = charbonnier(cover_lowpass, stego_lowpass)
            total_loss = conceal_loss + reveal_loss + intrinsic_loss
            if args.norm_train:
                total_loss = total_loss + restrict_loss_function(encode_img)
            sum_loss.append(total_loss.item())
            sum_conceal_loss.append(conceal_loss.item())
            sum_reveal_loss.append(reveal_loss.item())
            sum_intrinsic_loss.append(intrinsic_loss.item())

            # backward
            total_loss.backward()
            optim.step()
            optim.zero_grad()

        if not sum_loss:
            raise RuntimeError("Training loader produced no batches")

        epoch_message = (
            f"epoch:{i_epoch} total_loss:{np.mean(sum_loss)}"
            f" conceal_loss:{np.mean(sum_conceal_loss)}"
            f" reveal_loss:{np.mean(sum_reveal_loss)}"
            f" intrinsic_loss:{np.mean(sum_intrinsic_loss)}"
        )

        # valid
        if i_epoch % args.val_freq == 0:
            print("validation begin:")
            with torch.no_grad():
                model.eval()

                validation_metrics = []

                for batch in val_loader:
                    cover, secret = unpack_batch(batch, num_secret, args.device)
                    encode_img, decode_img, _, _ = model(cover, secret)
                    decode_img = torch.clamp(decode_img, 0, 1)
                    encode_img = torch.clamp(encode_img, 0, 1)
                    if not single:
                        secret = rearrange(secret, 'b (n c) h w -> (b n) c h w', n=num_secret)
                        decode_img = rearrange(decode_img, 'b (n c) h w -> (b n) c h w', n=num_secret)
                    validation_metrics.append(torch.stack((
                        calculate_metrics_torch(cover, encode_img),
                        calculate_metrics_torch(secret, decode_img),
                    )))

                if not validation_metrics:
                    raise RuntimeError("Validation loader produced no batches")
                metric_means = torch.stack(validation_metrics).mean(dim=0).cpu().tolist()
                (psnr_cover, ssim_cover), (psnr_secret, ssim_secret) = metric_means
                epoch_message += (
                    f" PSNR_cover:{psnr_cover} PSNR_secret:{psnr_secret}"
                    f" SSIM_cover:{ssim_cover} SSIM_secret:{ssim_secret}"
                )

        print(epoch_message)
        # Append and close each epoch so resumed training preserves existing logs.
        with open(log_path, 'a', encoding='utf-8') as log:
            log.write(epoch_message + '\n')

        completed_epochs = i_epoch + 1
        if completed_epochs % args.latest_freq == 0 or completed_epochs % args.save_freq == 0:
            checkpoint = {
                'epoch': completed_epochs,
                'num_secret': num_secret,
                'opt': optim.state_dict(),
                'scheduler': scheduler.state_dict(),
                'encoder': encoder.state_dict(),
                'decoder': decoder.state_dict(),
            }
            if completed_epochs % args.latest_freq == 0:
                temporary_path = latest_checkpoint_path.with_suffix(".pth.tmp")
                torch.save(checkpoint, temporary_path)
                os.replace(temporary_path, latest_checkpoint_path)
                print("latest checkpoint saved:", latest_checkpoint_path)
            if completed_epochs % args.save_freq == 0:
                model_path = args.epoch_path(num_secret, completed_epochs)
                torch.save(checkpoint, model_path)

    torch.save({'num_secret': num_secret,
                'opt': optim.state_dict(),
                'encoder': encoder.state_dict(),
                'decoder': decoder.state_dict()}, args.final_path(num_secret))
