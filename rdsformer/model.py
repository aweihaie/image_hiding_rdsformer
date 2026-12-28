import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.layers import DropPath
from einops import rearrange
from restormer_arch import TransformerBlock as RestormerTransformerBlock
from restormer_arch import TransformerBlock2 as RestormerTransformerBlock2
if __package__:
    from .models.mamba_vision import MambaVisionMixer
else:
    from models.mamba_vision import MambaVisionMixer


# IHEMD represents one RGB image with three IMFs and one residue.  Each
# component has three channels, so a transformed image has 12 channels while
# retaining its original spatial resolution.
RGB_CHANNELS = 3
IHEMD_IMAGE_CHANNELS = 4 * RGB_CHANNELS
IHEMD_EMBED_DIM = 16


class ReversibleIHEMD(nn.Module):
    """Single-ensemble IHEMD with three RGB components and a residual."""

    def __init__(self):
        super().__init__()
        # Fixed 3x3 Gaussian (sigma=1). Keep existing checkpoints compatible.
        x = torch.arange(-1, 2, dtype=torch.float32)
        weights = torch.exp(-0.5 * x.square())
        weights = weights / weights.sum()
        self.register_buffer("kernel", torch.outer(weights, weights), persistent=False)

    def gaussian_blur(self, img):
        channels = img.shape[1]
        kernel = self.kernel.to(img).expand(channels, 1, 3, 3)
        padded = nn.functional.pad(img, (1, 1, 1, 1), mode="reflect")
        return nn.functional.conv2d(padded, kernel, groups=channels)

    def ihemd(self, img):
        imfs = []
        residue = img
        for _ in range(3):
            # Preserve the original subtraction order for component supervision.
            mean_env = residue - self.gaussian_blur(residue)
            imfs.append(residue - mean_env)
            residue = mean_env
        return torch.cat([*imfs, residue], dim=1)

    def reconstruct(self, components):
        return torch.stack(components.split(RGB_CHANNELS, dim=1)).sum(dim=0)


class Mlp(nn.Module):
    """
    MLP of the transformer layer
    input : x(B,N,C)
    Args:
        in_features: the dim of the input features
        hidden_features: the hidden dim of the MLP
        out_features: the dim of the output features
        act_layers: the act function of the MLP, default GELU
        drop: dropout ratio
    returns: (B,N,C)
    """

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PEG_Conv(nn.Module):
    """Conditional position encode generator, using depth-wise convolution

    Args:
        input: (B,C,H,W), based on patch
        dim: the dim of the heads' token
    """

    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)

    def forward(self, x):
        pe = self.conv(x)
        return pe


class ConditinoalAttention(nn.Module):
    r""" Global attention with conditional positional encoding.

    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
        drop_key (bool, optional): Using dropkey or not. Default: False
    """

    def __init__(self, dim, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0., drop_key=False):

        super().__init__()
        self.num_heads = num_heads
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.drop_key = drop_key

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)   
        self.attn_drop = nn.Dropout(attn_drop) 
        self.proj = nn.Linear(dim, dim)  
        self.proj_drop = nn.Dropout(proj_drop) 

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        Args:
            x: input features with shape of (B, N, C)
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2,
                                                                                         0, 3, 1, 4).contiguous()  # (3,B*num_windows,heads,N,head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))    # q:(B, heads, N, C), att:(B, heads, N, N)

        # Drop key
        if self.drop_key:
            m_r = torch.ones_like(attn)*0.1
            attn = attn+torch.bernoulli(m_r)*-1e12

        attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)    # x:(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def PatchReverse(x, patch_size):
    """Transform the tokens back to image

    input:
        x: (B, N, C), N = (ph pw): Token representation.
    returns:
        x: (B,C,H,W)

    """
    _, N, _ = x.shape
    p1 = p2 = int(N**0.5)    
    x = rearrange(x, 'b (p1 p2) (ph pw c) -> b c (p1 ph) (p2 pw)', p1=p1, p2=p2, ph=patch_size, pw=patch_size).contiguous()
    return x


def PatchDivide(x, patch_size):
    """Transform the image to tokens.

    input:
        x: (B,C,H,W)
    returns:
        x: (B, N, C)
    """
    x = rearrange(x, 'b c (p1 h) (p2 w) -> b (p1 p2) (h w c)', h=patch_size, w=patch_size).contiguous()
    return x


class DownSampler(nn.Module):
    """Down sample the feature map.
    """

    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return x


class UpSampler(nn.Module):
    """Up sample the feature map."""

    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels=in_channel, out_channels=out_channel, kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        return x


class Mamba_Enhanced_BottleNeck_Block(nn.Module):
    """MambaVision block for the token sequence inside GEB."""

    def __init__(self, dim, mlp_ratio=4., drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(
                f'MambaVisionMixer requires an even feature dimension, got {dim}'
            )

        self.norm1 = norm_layer(dim)
        self.mamba = MambaVisionMixer(
            d_model=dim,
            d_state=8,
            d_conv=3,
            expand=1,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x):
        x = x + self.drop_path(self.mamba(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class Global_Enhanced_BottleNeck_Block(nn.Module):
    """Global self-attention and an MLP on the bottleneck token sequence."""

    def __init__(self, dim, num_heads,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, drop_key=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = ConditinoalAttention(
            dim, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, drop_key=drop_key)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class GEB(nn.Module):
    """Add positional encoding, then alternate Mamba and global attention blocks."""

    def __init__(self, dim, num_heads, patch_size, depth,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm, use_checkpoint=False, drop_key=False):
        super().__init__()
        if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
            raise ValueError(
                f'Hybrid GEB depth must be a positive integer, got {depth}'
            )

        self.use_checkpoint = use_checkpoint
        self.patch_size = patch_size
        if isinstance(drop_path, (list, tuple)):
            if len(drop_path) != depth:
                raise ValueError(
                    f'drop_path must contain {depth} values, got {len(drop_path)}'
                )
            drop_path_rates = list(drop_path)
        else:
            drop_path_rates = [drop_path] * depth

        blocks = []
        for i in range(depth):
            if i % 2 == 0:
                block = Mamba_Enhanced_BottleNeck_Block(
                    dim=dim,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    drop_path=drop_path_rates[i],
                    norm_layer=norm_layer,
                )
            else:
                block = Global_Enhanced_BottleNeck_Block(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path_rates[i],
                    norm_layer=norm_layer,
                    drop_key=drop_key,
                )
            blocks.append(block)

        self.blocks = nn.ModuleList(blocks)
        self.pe_generator = PEG_Conv(dim)

    def forward(self, x):
        x = PatchDivide(x, self.patch_size)
        N = x.shape[1]
        x = rearrange(x, 'b (h w) c -> b c h w ', h=int(N**0.5), w=int(N**0.5)).contiguous()  # Reshape the token sequence into a spatial feature map.
        pe = self.pe_generator(x)  
        x = x+pe  
        x = rearrange(x, ' b c h w -> b (h w) c').contiguous() 
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        x = PatchReverse(x, self.patch_size)
        return x

class Restormer_Layer(nn.Module):

    def __init__(self, dim, patch_size, depth, num_heads,
                 ffn_expansion_factor=2.66, bias=False,
                 layer_norm_type='WithBias', use_checkpoint=False):
        super().__init__()
        patch_area = patch_size ** 2
        if dim % patch_area != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by patch_size**2 ({patch_area})"
            )
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})"
            )

        self.dim = dim
        self.feature_dim = dim // patch_area
        self.patch_size = patch_size
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            (RestormerTransformerBlock if index % 2 == 0 else RestormerTransformerBlock2)(
                dim=dim,
                num_heads=num_heads,
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                LayerNorm_type=layer_norm_type,
            )
            for index in range(depth)
        ])

    def forward(self, x):
        _, channels, height, width = x.shape
        patch_size = self.patch_size

        if channels != self.feature_dim:
            raise ValueError(
                f"expected {self.feature_dim} input channels, got {channels}"
            )
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(
                f"input size ({height}, {width}) must be divisible by "
                f"patch_size ({patch_size})"
            )

        x = rearrange(
            x,
            'b c (h ph) (w pw) -> b (ph pw c) h w',
            ph=patch_size,
            pw=patch_size,
        ).contiguous()

        for block in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(block, x)
            else:
                x = block(x)

        x = rearrange(
            x,
            'b (ph pw c) h w -> b c (h ph) (w pw)',
            ph=patch_size,
            pw=patch_size,
        ).contiguous()
        return x


class RDSFormer(nn.Module):

    def __init__(self, img_resolution, input_dim=2 * 12,
                 output_dim=12,
                 cnn_emb_dim=16,
                 output_act=None, patch_size=2,
                 num_heads=[1, 2, 4, 8, 16, 16, 8, 4, 2], window_size=8,
                 depth=[1, 1, 1, 1, 4, 1, 1, 1, 1], depth_tr=[2, 2, 2, 2, 2, 2, 2, 2], mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, use_checkpoint=False, drop_key=False,
                 restormer_ffn_expansion_factor=2.66, restormer_bias=False,
                 restormer_layer_norm_type='WithBias'):
        super().__init__()
        self.dim = cnn_emb_dim
        self.token_dim = (patch_size**2)*cnn_emb_dim
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.embedding = nn.Conv2d(input_dim, self.dim, 3, 1, 1)
        # Keep all encoder and decoder stages on the standard dim multiples.
        self.encoder_level1_channels = self.dim*2
        if output_act:
            self.output_act = output_act()
        else:
            self.output_act = None

        # encoder
        self.encoderlayer_0 = Restormer_Layer(
            dim=self.token_dim,
            patch_size=patch_size,
            depth=depth[0] * depth_tr[0],
            num_heads=num_heads[0],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )
        self.downsampler_0 = DownSampler(self.dim, self.dim*2)

        self.encoderlayer_1 = Restormer_Layer(
            dim=(patch_size**2)*self.encoder_level1_channels,
            patch_size=patch_size,
            depth=depth[1] * depth_tr[1],
            num_heads=num_heads[1],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )
        self.downsampler_1 = DownSampler(
            self.encoder_level1_channels, self.dim*4
        )

        self.encoderlayer_2 = Restormer_Layer(
            dim=self.token_dim*4,
            patch_size=patch_size,
            depth=depth[2] * depth_tr[2],
            num_heads=num_heads[2],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )
        self.downsampler_2 = DownSampler(self.dim*4, self.dim*8)

        self.encoderlayer_3 = Restormer_Layer(
            dim=self.token_dim*8,
            patch_size=patch_size,
            depth=depth[3] * depth_tr[3],
            num_heads=num_heads[3],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )
        self.downsampler_3 = DownSampler(self.dim*8, self.dim*16)

        # bottleneck
        self.bottleneck = GEB(
            dim=self.token_dim * 16, num_heads=num_heads[4], patch_size=patch_size,
            depth=depth[4], mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop, attn_drop=attn_drop, drop_path=drop_path, norm_layer=norm_layer,
            use_checkpoint=use_checkpoint, drop_key=drop_key,
        )

        # decoder
        self.upsampler_0 = UpSampler(self.dim*16, self.dim*8)
        self.decoderlayer_0 = Restormer_Layer(
            dim=self.token_dim*16,
            patch_size=patch_size,
            depth=depth[5] * depth_tr[4],
            num_heads=num_heads[5],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )

        self.upsampler_1 = UpSampler(self.dim*16, self.dim*4)
        self.decoderlayer_1 = Restormer_Layer(
            dim=self.token_dim*8,
            patch_size=patch_size,
            depth=depth[6] * depth_tr[5],
            num_heads=num_heads[6],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )

        self.upsampler_2 = UpSampler(self.dim*8, self.dim*2)
        self.decoderlayer_2 = Restormer_Layer(
            dim=self.token_dim*4,
            patch_size=patch_size,
            depth=depth[7] * depth_tr[6],
            num_heads=num_heads[7],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )

        self.upsampler_3 = UpSampler(self.dim*4, self.dim)
        self.decoderlayer_3 = Restormer_Layer(
            dim=self.token_dim*2,
            patch_size=patch_size,
            depth=depth[8] * depth_tr[7],
            num_heads=num_heads[8],
            ffn_expansion_factor=restormer_ffn_expansion_factor,
            bias=restormer_bias,
            layer_norm_type=restormer_layer_norm_type,
            use_checkpoint=use_checkpoint,
        )

        self.output_proj = nn.Conv2d(self.dim*2, output_dim, 3, 1, 1)

    def forward(self, x):
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} input channels, got "
                f"{x.shape[1]}"
            )

        # Feed the transformed cover/secret tensor directly into the U-Net.
        x = self.embedding(x)

        # encode
        conv0 = self.encoderlayer_0(x)
        pool0 = self.downsampler_0(conv0)

        conv1 = self.encoderlayer_1(pool0)
        pool1 = self.downsampler_1(conv1)

        conv2 = self.encoderlayer_2(pool1)
        pool2 = self.downsampler_2(conv2)

        conv3 = self.encoderlayer_3(pool2)
        pool3 = self.downsampler_3(conv3)

        # bottle neck
        bottle = self.bottleneck(pool3)

        # decode
        up0 = self.upsampler_0(bottle)
        deconv0 = torch.cat([up0, conv3], 1)
        deconv0 = self.decoderlayer_0(deconv0)

        up1 = self.upsampler_1(deconv0)
        deconv1 = torch.cat([up1, conv2], 1)
        deconv1 = self.decoderlayer_1(deconv1)

        up2 = self.upsampler_2(deconv1)
        deconv2 = torch.cat([up2, conv1], 1)
        deconv2 = self.decoderlayer_2(deconv2)

        up3 = self.upsampler_3(deconv2)
        deconv3 = torch.cat([up3, conv0], 1)
        deconv3 = self.decoderlayer_3(deconv3)

        output = self.output_proj(deconv3)
        if self.output_act:
            output = self.output_act(output)
        return output


class RDSFormerInputOnly(nn.Module):
    """Hide N secrets in one RGB cover. Secrets use consecutive RGB channel groups."""

    decoder_input_channels = RGB_CHANNELS

    def __init__(self, img_resolution, use_model="RDSFormer-B", output_act=None, *,
                 num_secret=1, clamp_before_decode=None):
        super().__init__()
        if not isinstance(num_secret, int) or num_secret < 1:
            raise ValueError("num_secret must be a positive integer")
        self.num_secret = num_secret

        self.clamp_before_decode = (num_secret > 1) if clamp_before_decode is None else clamp_before_decode
        self.decoder_output_channels = num_secret * IHEMD_IMAGE_CHANNELS
        self.emd = ReversibleIHEMD()
        options = dict(img_resolution=img_resolution, cnn_emb_dim=IHEMD_EMBED_DIM)
        if use_model == "RDSFormer-S":
            options.update(
                drop_key=False,
                patch_size=2,
                output_act=output_act,
                depth=[1, 1, 1, 1, 2, 1, 1, 1, 1],
                depth_tr=[2] * 8,
            )
        elif use_model == "RDSFormer-L":
            options.update(depth=[2] * 9)
        elif use_model != "RDSFormer-B":
            raise ValueError(f"Unknown RDSFormer variant: {use_model}")

        self.encoder = RDSFormer(
            input_dim=(num_secret + 1) * IHEMD_IMAGE_CHANNELS, output_dim=RGB_CHANNELS, **options
        )
        self.decoder = RDSFormer(
            input_dim=self.decoder_input_channels,
            output_dim=self.decoder_output_channels,
            **options,
        )

    def _hide(self, cover, secret):
        cover_ihemd = self.emd.ihemd(cover)

        secret_rgb = rearrange(secret, 'b (n c) h w -> (b n) c h w', n=self.num_secret, c=RGB_CHANNELS)
        secret_ihemd = rearrange(
            self.emd.ihemd(secret_rgb), '(b n) c h w -> b (n c) h w', n=self.num_secret
        )
        msg = torch.cat([cover_ihemd, secret_ihemd], dim=1)
        return self.encoder(msg), cover_ihemd[:, :RGB_CHANNELS], secret_ihemd

    def extract(self, encode_img, *, return_components=False):
        """Reconstruct each secret separately from its own four RGB components."""

        decoder_input = encode_img.clamp(0, 1) if self.clamp_before_decode else encode_img
        predicted = self.decoder(decoder_input)
        components = rearrange(predicted, 'b (n c) h w -> (b n) c h w', n=self.num_secret)
        decode_img = rearrange(
            self.emd.reconstruct(components), '(b n) c h w -> b (n c) h w', n=self.num_secret
        )

        stego_lowpass = self.emd.gaussian_blur(encode_img) if self.training else None
        if return_components:
            return decode_img, stego_lowpass, predicted
        return decode_img, stego_lowpass

    def forward(self, cover, secret, *, return_components=False):
        """Optionally append target and predicted secret components for training."""
        encode_img, cover_lowpass, secret_ihemd = self._hide(cover, secret)
        decode_img, stego_lowpass, predicted = self.extract(encode_img, return_components=True)
        outputs = (encode_img, decode_img, cover_lowpass, stego_lowpass)
        if return_components:
            return (*outputs, secret_ihemd, predicted)
        return outputs
