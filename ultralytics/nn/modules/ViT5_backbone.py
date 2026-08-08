import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from math import pi
import math

from timm.models.vision_transformer import Mlp, _cfg
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.models.registry import register_model
from einops import rearrange, repeat

try:
    from flash_attn import flash_attn_qkvpacked_func
except ImportError:
    pass

# ================= 新增: 支援動態尺寸的 PatchEmbed =================
class PatchEmbed(nn.Module):
    """ 
    Image to Patch Embedding that supports dynamic input sizes (For YOLO) 
    忽略 timm 內建嚴格的 img_size 限制
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        # 用於提供初始化需要的 num_patches 參數
        self.num_patches = (img_size // patch_size[0]) * (img_size // patch_size[1])
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        # 允許任意 [B, C, H, W] 輸入，不受限於 init 的 img_size
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x
# ===================================================================

def broadcat(freqss, dim = -1):
    num_freqss = len(freqss)
    shape_lens = set(list(map(lambda t: len(t.shape), freqss)))
    assert len(shape_lens) == 1, 'freqss must all have the same number of dimensions'
    shape_len = list(shape_lens)[0]
    dim = (dim + shape_len) if dim < 0 else dim
    dims = list(zip(*map(lambda t: list(t.shape), freqss)))
    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]
    assert all([*map(lambda t: len(set(t[1])) <= 2, expandable_dims)]), 'invalid dimensions for broadcastable concatentation'
    max_dims = list(map(lambda t: (t[0], max(t[1])), expandable_dims))
    expanded_dims = list(map(lambda t: (t[0], (t[1],) * num_freqss), max_dims))
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*map(lambda t: t[1], expanded_dims)))
    freqss = list(map(lambda t: t[0].expand(*t[1]), zip(freqss, expandable_shapes)))
    return torch.cat(freqss, dim = dim)

def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = torch.stack((-x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')

class VisionRotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        pt_seq_len=14,
        custom_freqs = None,
        freqs_for = 'lang',
        theta = 10000,
        max_freq = 10,
        num_freqs = 1,
    ):
        super().__init__()
        if custom_freqs:
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f'unknown modality {freqs_for}')

        self.pt_seq_len=pt_seq_len
        self.register_buffer("freqs", freqs)

    def forward(self, x, pH=None, pW=None): 
        # Support dynamic pH and pW for non-square images (YOLO Object Detection)
        if pH is None or pW is None:
            ft_seq_len = int(math.sqrt(x.shape[1]))
            pH, pW = ft_seq_len, ft_seq_len

        # AMP Safe: Generate on correct device and dtype, then cast appropriately
        t_h = torch.arange(pH, dtype=torch.float32, device=x.device) / pH * self.pt_seq_len
        t_w = torch.arange(pW, dtype=torch.float32, device=x.device) / pW * self.pt_seq_len

        freqs_to_dev = self.freqs.to(x.device)
        freqs_h = torch.einsum('..., f -> ... f', t_h, freqs_to_dev)
        freqs_w = torch.einsum('..., f -> ... f', t_w, freqs_to_dev)

        freqs_h = repeat(freqs_h, '... n -> ... (n r)', r = 2)
        freqs_w = repeat(freqs_w, '... n -> ... (n r)', r = 2)
        
        freqs = broadcat((freqs_h[:, None, :], freqs_w[None, :, :]), dim = -1)

        # Convert back to input precision (e.g. float16 for AMP)
        freqs = freqs.to(x.dtype)
        freqs_cos = freqs.cos().view(-1, 1, freqs.shape[-1])
        freqs_sin = freqs.sin().view(-1, 1, freqs.shape[-1])
        return x * freqs_cos + rotate_half(x) * freqs_sin

def rotate_freqs(freqs, angle_deg):
    assert freqs.ndim == 4 and freqs.shape[0] == freqs.shape[1], "Input must have shape (n, n, d1, d2)"
    n, _, d1, d2 = freqs.shape
    freq_type = freqs.dtype
    angle_rad = math.radians(angle_deg)
    freqs = freqs.reshape(n, n, -1).permute(2, 0, 1).unsqueeze(0)
    theta = torch.tensor([
        [ math.cos(angle_rad), -math.sin(angle_rad), 0.0],
        [ math.sin(angle_rad),  math.cos(angle_rad), 0.0]
    ], dtype=torch.float32, device=freqs.device).unsqueeze(0)
    freqs = freqs.to(torch.float32)
    grid = F.affine_grid(theta, freqs.size(), align_corners=True)
    rotated = F.grid_sample(freqs, grid, mode='bilinear', padding_mode='border', align_corners=True)
    rotated = rotated.squeeze(0).permute(1, 2, 0).to(freq_type)
    return rotated.reshape(n, n, d1, d2)

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., flash=True,
                 rope_size=0, rope_reg_size=0, num_registers=0, reg_theta=10000, qk_norm=False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.flash = flash
        self.num_registers = num_registers
        self.rope = VisionRotaryEmbedding(head_dim//2, rope_size) if rope_size > 0 else None
        self.rope_reg = VisionRotaryEmbedding(head_dim//2, rope_reg_size, theta=reg_theta) if rope_reg_size > 0 else None

        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)

    def forward(self, x, pH=None, pW=None):
        B, N, C = x.shape
        reg_idx = N - self.num_registers

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.unbind(dim=2)

        if self.qk_norm:
            qk_dtype = q.dtype
            q = self.q_norm(q).to(qk_dtype)
            k = self.k_norm(k).to(qk_dtype)

        if self.rope is not None:
            q = torch.cat((q[:, :1], self.rope(q[:, 1: reg_idx], pH, pW), q[:, reg_idx:]), dim=1)
            k = torch.cat((k[:, :1], self.rope(k[:, 1: reg_idx], pH, pW), k[:, reg_idx:]), dim=1)
        if self.rope_reg is not None:
            # registers are 1D, passing pH=None pW=None is fine
            q = torch.cat((q[:, :1], q[:, 1: reg_idx], self.rope_reg(q[:, reg_idx:])), dim=1)
            k = torch.cat((k[:, :1], k[:, 1: reg_idx], self.rope_reg(k[:, reg_idx:])), dim=1)
        
        if self.flash:
            qkv = torch.stack([q, k, v], dim=2)
            x = flash_attn_qkvpacked_func(qkv).reshape(B, N, C)
        else:
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q = q * self.scale
            attn = (q @ k.transpose(-2, -1))
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.SiLU, drop=0.,
                 norm_layer=nn.LayerNorm, subln=False,):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(in_features, hidden_features, bias=False)
        self.act = act_layer()
        self.ffn_ln = norm_layer(hidden_features) if subln else nn.Identity()
        self.w3 = nn.Linear(hidden_features, out_features, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = self.act(x1) * x2
        x = self.ffn_ln(hidden)
        x = self.w3(x)
        x = self.drop(x)
        return x
    
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, Attention_block=Attention, Mlp_block=Mlp, init_values=1e-4,
                 flash=True, rope_size=0, rope_reg_size=0, reg_theta=10000, num_registers=0, qk_norm=False, layer_scale=True):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention_block(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, flash=flash,
            rope_size=rope_size, rope_reg_size=rope_reg_size, num_registers=num_registers, qk_norm=qk_norm, reg_theta=reg_theta)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp_block(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.layer_scale = layer_scale
        if layer_scale:
            self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)),requires_grad=True)
            self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)),requires_grad=True)

    def forward(self, x, pH=None, pW=None):
        if self.layer_scale:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x), pH, pW))
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.attn(self.norm1(x), pH, pW))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x        

# ================= 新增: ViTAdapter 對齊 YOLO11 Neck =================
class ViTAdapter(nn.Module):
    """
    透過反捲積與捲積，將 ViT 單一深度的特徵 (Stride 16) 轉換為 YOLO 需的多尺度特徵：
    P2 (Stride 4), P3 (Stride 8), P4 (Stride 16), P5 (Stride 32)
    """
    def __init__(self, embed_dim):
        super().__init__()
        # 1/4 尺度 (stride 4) - 2次反卷積
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dim // 4),
            nn.GELU()
        )
        # 1/8 尺度 (stride 8) - 1次反卷積
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU()
        )
        # 1/16 尺度 (stride 16) - 保持
        self.identity = nn.Identity()
        # 1/32 尺度 (stride 32) - 1次下採樣
        self.down2 = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim * 2),
            nn.GELU()
        )

    def forward(self, features, H, W):
        # features 為提取的4個深度的特徵 (List)
        f1, f2, f3, f4 = features
        B, _, C = f1.shape
        
        # [B, N, C] -> [B, C, H, W]
        f1 = f1.transpose(1, 2).reshape(B, C, H, W).contiguous()
        f2 = f2.transpose(1, 2).reshape(B, C, H, W).contiguous()
        f3 = f3.transpose(1, 2).reshape(B, C, H, W).contiguous()
        f4 = f4.transpose(1, 2).reshape(B, C, H, W).contiguous()

        c2 = self.up4(f1)    # 1/4
        c3 = self.up2(f2)    # 1/8
        c4 = self.identity(f3) # 1/16
        c5 = self.down2(f4)  # 1/32

        return [c2, c3, c4, c5]
# ====================================================================

class vit_models(nn.Module):
    def __init__(self, img_size=224,  patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.,
                 qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm, ape=True,
                 block_layers=Block, Patch_layer=PatchEmbed, act_layer=nn.GELU, Attention_block=Attention, Mlp_block=Mlp,
                 init_scale=1e-4, flash=True, rope=False, num_registers=0, qk_norm=False, reg_theta=10000, layer_scale=True, **kwargs):
        super().__init__()       
        self.dropout_rate = drop_rate  
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.num_registers = num_registers

        self.patch_embed = Patch_layer(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # 動態獲取 patch_size，以支援 YOLO 大小輸入
        self.patch_size_hw = to_2tuple(patch_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_registers, embed_dim)) if num_registers > 0 else None

        rope_reg_size = int(num_registers ** 0.5) if num_registers > 0 else 0
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim)) if ape else None

        dpr = [drop_path_rate for i in range(depth)]
        self.blocks = nn.ModuleList([
            block_layers(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=0.0, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                act_layer=act_layer,Attention_block=Attention_block,Mlp_block=Mlp_block,init_values=init_scale,
                flash=flash, rope_size=img_size // patch_size if rope else 0,
                rope_reg_size=rope_reg_size, num_registers=num_registers,
                qk_norm=qk_norm, reg_theta=reg_theta, layer_scale=layer_scale)
            for i in range(depth)])
           
        self.norm = norm_layer(embed_dim)

        # 這裡設定抽取多尺度特徵的深度節點
        self.out_indices = [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        self.adapter = ViTAdapter(embed_dim)

        # 原本做分類用的，保留但訓練 YOLO 時不啟用
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.cls_token, std=.02)
        if ape:
            trunc_normal_(self.pos_embed, std=.02)
        if num_registers > 0:
            trunc_normal_(self.reg_token, std=.02)
        self.apply(self._init_weights)

        # ================= 解決 YOLO 中 tensor.insert() 報錯問題 =================
        self.width_list = []
        try:
            self.eval() 
            dummy_input = torch.randn(1, in_chans, img_size, img_size)
            with torch.no_grad():
                 features = self.forward(dummy_input)
            self.width_list = [f.size(1) for f in features]
            self.train() 
        except Exception as e:
            print(f"Error during dummy forward pass for width_list calculation: {e}")
            self.width_list = [embed_dim // 4, embed_dim // 2, embed_dim, embed_dim * 2] 
            self.train() 
        # =========================================================================

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
            
    def _interpolate_pos_encoding(self, x, pH, pW):
        # 用於動態適配不同的輸入解析度 (YOLO 特性)
        N = self.pos_embed.shape[1]
        if N == pH * pW:
            return self.pos_embed
        dim = x.shape[-1]
        old_size = int(math.sqrt(N))
        pos_embed = self.pos_embed.reshape(1, old_size, old_size, dim).permute(0, 3, 1, 2)
        pos_embed = F.interpolate(pos_embed, size=(pH, pW), mode='bicubic', align_corners=False)
        return pos_embed.permute(0, 2, 3, 1).flatten(1, 2)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'reg_token'}

    def get_classifier(self):
        return self.head
    
    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        B, C_in, H, W = x.shape
        # 計算動態的 Patch 長寬
        pH = H // self.patch_size_hw[0]
        pW = W // self.patch_size_hw[1]

        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        registers = self.reg_token.expand(B, -1, -1) if self.reg_token is not None else None
        
        if self.pos_embed is not None:
            pos_embed = self._interpolate_pos_encoding(x, pH, pW)
            x = x + pos_embed
        
        x = torch.cat((cls_tokens, x), dim=1)
        if registers is not None:
            x = torch.cat((x, registers), dim=1)
            
        features = []
        for i , blk in enumerate(self.blocks):
            # 向下傳遞 pH, pW 以供 AMP RoPE 使用
            x = blk(x, pH, pW)
            if i in self.out_indices:
                # 扣除 CLS 與 REG token，只留下 Spatial Patch Tensors
                num_extra_tokens = 1 + self.num_registers
                patch_tokens = x[:, num_extra_tokens:]
                features.append(patch_tokens)
            
        # 返回多尺度特徵 List -> [P2, P3, P4, P5]
        return self.adapter(features, pH, pW)

    def forward(self, x):
        # YOLO Backbone 行為: 返回包含多個層級特徵的 list
        return self.forward_features(x)
    
@register_model
def vit5_tiny(img_size=224, **kwargs):
    model = vit_models(
        img_size=img_size, patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=False, num_registers=4, flash=False,
        norm_layer=partial(RMSNorm, eps=1e-6), block_layers=Block, rope=True, rope_reg=True, reg_theta=100, qk_norm=True, **kwargs)
    return model

@register_model
def vit5_small(img_size=224, **kwargs):
    model = vit_models(
        img_size=img_size, patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=False, num_registers=4, flash=False,
        norm_layer=partial(RMSNorm, eps=1e-6), block_layers=Block, rope=True, rope_reg=True, reg_theta=100, qk_norm=True, **kwargs)
    return model

@register_model
def vit5_base(img_size=224, **kwargs):
    model = vit_models(
        img_size=img_size, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=False, num_registers=4, flash=False,
        norm_layer=partial(RMSNorm, eps=1e-6), block_layers=Block, rope=True, rope_reg=True, reg_theta=100, qk_norm=True, **kwargs)
    return model

@register_model
def vit5_large(img_size=224, **kwargs):
    model = vit_models(
        img_size=img_size, patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=False, num_registers=4, flash=False,
        norm_layer=partial(RMSNorm, eps=1e-6), block_layers=Block, rope=True, rope_reg=True, reg_theta=100, qk_norm=True, **kwargs)
    return model

@register_model
def vit5_xlarge(img_size=224, **kwargs):
    model = vit_models(
        img_size=img_size, patch_size=16, embed_dim=1152, depth=28, num_heads=16, mlp_ratio=4, qkv_bias=False, num_registers=4, flash=False,
        norm_layer=partial(RMSNorm, eps=1e-6), block_layers=Block, rope=True, rope_reg=True, reg_theta=100, qk_norm=True, **kwargs)
    return model

# ================= 測試區塊 =================
if __name__ == '__main__':
    print("--- 建立 vit5_small 模型測試 (適配 YOLO) ---")
    img_h, img_w = 640, 640 # YOLO 常用尺寸
    model = vit5_small(img_size=img_h)
    print("模型建立成功!")
    print("對齊 YOLO 的特徵維度 (width_list):", model.width_list)

    input_tensor = torch.rand(2, 3, img_h, img_w)
    print(f"\n--- 執行 Forward Pass (輸入形狀: {input_tensor.shape}) ---")
    model.eval()
    
    # 支援 AMP 精度測試
    with torch.cuda.amp.autocast() if torch.cuda.is_available() else torch.autocast('cpu'):
        with torch.no_grad():
            output_features = model(input_tensor)
            
    print("Forward Pass 執行成功!")
    print("輸出的金字塔特徵圖形狀 (對齊 SMT 和 YOLO):")
    for i, features in enumerate(output_features):
        print(f"P{i+2} 特徵 (對應 Stride {4 * (2**i)}): {features.shape}")

    runtime_widths = [f.size(1) for f in output_features]
    assert model.width_list == runtime_widths, "Width list 與實際輸出不符！"
    print("動態 width_list 核對無誤，可無縫接入 YOLO。")