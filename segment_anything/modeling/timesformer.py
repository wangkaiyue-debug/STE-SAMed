# import torch
# from torch import nn
#
#
# class TimeSformer(nn.Module):
#     def __init__(
#             self,
#             in_channels: int,#初始化输入特征通道数，需与SAMed编码器输出一致
#             out_channels: int,#输出特征通道数，通常与in_channels相同
#             num_heads: int = 8,#多头注意力头数
#             num_layers: int = 3,#transformer堆叠的层数
#             temporal_size: int = 8#时间维度的长度，默认8帧
#     ) -> None:
#         """
#         TimeSformer模块处理视频时序特征
#
#         参数:
#             in_channels:  输入特征通道数（需与SAMed编码器输出一致）
#             out_channels: 输出特征通道数（通常与输入相同）
#             num_heads:    多头注意力头数
#             num_layers:   时空注意力层数
#             temporal_size: 时序长度（默认为8帧）
#         """
#         super().__init__()#初始化nn.Module
#         self.temporal_size = temporal_size
#         #调整输入通道数，若in_channels==out_channels,则使用 nn.Identity() 保持不变。若 in_channels ≠ out_channels，则使用 1x1 卷积调整通道数。
#         self.channel_adjust = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
#
#         # 时空注意力模块--定义了timesformer的核心时空注意力模块SpatioTemporalBlock的堆叠层，其作用是多层次的提取时序信息和空间信息
#         self.blocks = nn.ModuleList([
#             SpatioTemporalBlock(out_channels, num_heads)
#             for _ in range(num_layers)
#         ])
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         输入:
#             x: [B, C, H, W] 来自SAMed编码器的空间特征，B必须等于temporal_size
#         输出:
#             [B, C', H, W] 时序特征，空间尺寸与输入保持一致
#         """
#         B, C, H, W = x.shape
#         # assert B == self.temporal_size, f"输入batch_size必须为{self.temporal_size}"
#
#         # 通道调整 [B, C, H, W] -> [B, C', H, W]
#         x = self.channel_adjust(x)#解包x的形状，获取[B, C, H, W]
#
#         # 重塑为时空格式 [1, T, C', H, W]，相当于输入了一个batch的完整时序数据
#         x = x.unsqueeze(0)  # [1, T, C', H, W]
#
#         # 应用时空变换
#         for block in self.blocks:
#             x = block(x)
#
#         return x.squeeze(0)  # 恢复为 [T, C', H, W]
#
#
# # 修改后的SpatioTemporalBlock类
# class SpatioTemporalBlock(nn.Module):
#     """时空注意力模块（时间注意力 -> 空间注意力 -> MLP）"""
#
#     def __init__(self, dim: int, num_heads: int):#dim：通道数（out_channels），num_heads：多头注意力头数
#         super().__init__()
#         # 时间注意力（每个空间位置跨时间）——跨帧提取时序特征
#         self.time_attn = Attention(dim, num_heads, temporal=True)
#         # 空间注意力（每帧内部空间关系）——在每一帧内部建模空间关系
#         self.space_attn = Attention(dim, num_heads, temporal=False)
#         # 前馈网络
#         self.mlp = nn.Sequential(
#             nn.LayerNorm(dim),#归一化
#             nn.Linear(dim, 4 * dim),#扩展特征维度
#             nn.GELU(),#激活
#             nn.Linear(4 * dim, dim)#降维回dim
#         )
#         self.norm = nn.LayerNorm(dim)  # 修复维度设置
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # 输入格式: [B, T, C, H, W]
#         B, T, C, H, W = x.shape#其中B=1
#
#         # --- 时间注意力 ---
#         # 合并空间维度 [B, T, C, H, W] -> [B*(H*W), T, C]
#         x_time = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, C)
#         x_time = self.time_attn(x_time)#计算时间注意力
#         x_time = x_time.view(B, H, W, C, T).permute(0, 4, 3, 1, 2)  # 恢复形状
#
#         # --- 空间注意力 ---
#         # 合并时序维度 [B, T, C, H, W] -> [B*T, H*W, C]
#         x_space = x.permute(0, 1, 3, 4, 2).reshape(B * T, H * W, C)
#         x_space = self.space_attn(x_space)#提取空间特征
#         x_space = x_space.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)  # 恢复形状
#
#         # --- 特征融合 ---
#         x = x + x_time
#         # x = x + x_time + x_space
#
#         # --- MLP处理 ---
#         # 调整维度顺序 [B, T, C, H, W] -> [B, T, H, W, C]
#         #B为一次处理的超声切片数，C为通道数，T为一组样本中每个样本的切片数
#         x = x.permute(0, 1, 3, 4, 2)
#         x_mlp = self.mlp(x)
#         x_mlp = x_mlp.permute(0, 1, 4, 2, 3)  # 恢复原维度
#
#         # --- 最终归一化 ---
#         # 合并所有维度除了通道 [B, T, C, H, W] -> [B*T*H*W, C]
#         x = x_mlp.permute(0, 1, 3, 4, 2).reshape(-1, C)
#         x = self.norm(x)
#         x = x.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)
#
#         return x
#
#
# class Attention(nn.Module):
#     """多头注意力基类"""
#
#     def __init__(self, dim: int, num_heads: int, temporal: bool):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = head_dim ** -0.5
#
#         self.qkv = nn.Linear(dim, dim * 3)
#         self.proj = nn.Linear(dim, dim)
#         self.temporal = temporal  # 是否为时间注意力
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # 输入x的形状取决于注意力类型：
#         # 时间注意力: [B*(H*W), T, C]
#         # 空间注意力: [B*T, H*W, C]
#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, N, head_dim]
#
#         attn = (q @ k.transpose(-2, -1)) * self.scale
#         attn = attn.softmax(dim=-1)
#
#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         return self.proj(x)

# import torch
# from torch import nn
# from .common import LayerNorm2d
#
#
# class TimeSformer(nn.Module):
#     def __init__(
#             self,
#             in_channels: int,
#             out_channels: int,
#             num_heads: int = 8,
#             num_layers: int = 3,
#             temporal_size: int = 8
#     ) -> None:
#         super().__init__()
#         self.temporal_size = temporal_size
#
#         # 通道调整层
#         self.channel_adjust = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity(),
#             LayerNorm2d(out_channels)  # 输入形状应为 [*, C, H, W]
#         )
#
#         # 时空模块
#         self.blocks = nn.ModuleList([
#             SpatioTemporalBlock(out_channels, num_heads)
#             for _ in range(num_layers)
#         ])
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         B, C, H, W = x.shape
#         assert B == self.temporal_size, f"Input batch size {B} != {self.temporal_size}"
#
#         # 通道调整 [T, C, H, W] -> [T, C', H, W]
#         x = self.channel_adjust(x)
#
#         # 重塑为时空格式 [1, T, C', H, W]
#         x = x.unsqueeze(0)
#
#         # 应用时空变换
#         for block in self.blocks:
#             x = block(x)
#
#         return x.squeeze(0)  # [T, C', H, W]
#
#
# class SpatioTemporalBlock(nn.Module):
#     def __init__(self, dim: int, num_heads: int):
#         super().__init__()
#         # 时间注意力
#         self.time_attn = MultiHeadAttention(dim, num_heads)
#         self.time_norm = nn.LayerNorm(dim)
#
#         # 空间注意力
#         self.space_attn = MultiHeadAttention(dim, num_heads)
#         self.space_norm = nn.LayerNorm(dim)
#
#         # MLP前馈
#         self.mlp = nn.Sequential(
#             nn.Linear(dim, 4 * dim),
#             nn.GELU(),
#             nn.Linear(4 * dim, dim)
#         )
#         self.mlp_norm = LayerNorm2d(dim)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """输入输出形状: [B, T, C, H, W]"""
#         B, T, C, H, W = x.shape
#
#         # === 时间注意力 ===
#         residual = x
#         # [B, T, C, H, W] -> [B, H*W, T, C]
#         x_time = x.permute(0, 3, 4, 1, 2).reshape(B, H * W, T, C)
#         x_time = self.time_norm(x_time)
#         x_time = self.time_attn(x_time)  # [B, H*W, T, C]
#         x_time = x_time.view(B, H, W, T, C).permute(0, 3, 4, 1, 2)  # [B, T, C, H, W]
#         x = residual + x_time
#
#         # === 空间注意力 ===
#         residual = x
#         # [B, T, C, H, W] -> [B*T, H*W, C]
#         x_space = x.permute(0, 1, 3, 4, 2).reshape(B * T, H * W, C)
#         x_space = self.space_norm(x_space)
#         x_space = self.space_attn(x_space)  # [B*T, H*W, C]
#         x_space = x_space.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)  # [B, T, C, H, W]
#         x = residual + x_space
#
#         # === MLP处理 ===
#         residual = x
#         # 合并时间维度到批次维度 [B, T, C, H, W] -> [B*T, C, H, W]
#         x_mlp = x.view(-1, C, H, W)
#         x_mlp = self.mlp_norm(x_mlp)  # LayerNorm2d需要[B*, C, H, W]
#
#         # 转换为序列处理模式 [B*T, C, H, W] -> [B*T, H*W, C]
#         x_mlp = x_mlp.permute(0, 2, 3, 1).reshape(-1, H * W, C)
#         x_mlp = self.mlp(x_mlp)
#
#         # 恢复形状 [B*T, H*W, C] -> [B, T, C, H, W]
#         x_mlp = x_mlp.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)
#         x = residual + x_mlp
#
#         return x
#
#
# class MultiHeadAttention(nn.Module):
#     def __init__(self, dim: int, num_heads: int):
#         super().__init__()
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads
#
#         self.qkv = nn.Linear(dim, dim * 3)
#         self.proj = nn.Linear(dim, dim)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """输入形状: [..., N, C]"""
#         orig_shape = x.shape
#         x = x.view(-1, x.size(-2), x.size(-1))  # [batch, N, C]
#
#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]
#
#         attn = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
#         attn = attn.softmax(dim=-1)
#
#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         return x.view(*orig_shape)

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        # x: [B, C, H, W]
        x = x.permute(0, 2, 3, 1)  # -> [B, H, W, C]
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # -> [B, C, H, W]
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5  # 缩放因子

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape   # [批次大小, 序列长度, 特征维度]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # each: [B, N, num_heads, head_dim]

        q = q.transpose(1, 2)  # [B, num_heads, N, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class SpatioTemporalBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.temporal_attn = MultiHeadAttention(dim, num_heads)
        self.temporal_norm = nn.LayerNorm(dim)

        self.spatial_attn = MultiHeadAttention(dim, num_heads)
        self.spatial_norm = nn.LayerNorm(dim)

        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape

        # === Temporal Attention ===
        residual = x
        x_temp = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        x_temp = self.temporal_norm(x_temp)
        x_temp = self.temporal_attn(x_temp)
        x_temp = x_temp.view(B, H, W, T, C).permute(0, 3, 4, 1, 2)
        x = residual + x_temp

        # === Spatial Attention ===
        residual = x
        x_spatial = x.permute(0, 1, 3, 4, 2).reshape(B * T, H * W, C)
        x_spatial = self.spatial_norm(x_spatial)
        x_spatial = self.spatial_attn(x_spatial)
        x_spatial = x_spatial.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)
        x = residual + x_spatial

        # === MLP ===
        residual = x
        x_mlp = x.permute(0, 1, 3, 4, 2).reshape(B * T * H * W, C)
        x_mlp = self.mlp_norm(x_mlp)
        x_mlp = self.mlp(x_mlp)
        x_mlp = x_mlp.view(B, T, H, W, C).permute(0, 1, 4, 2, 3)
        x = residual + x_mlp

        return x


class TimeSformer(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads=8, num_layers=3, temporal_size=8):
        super().__init__()
        self.temporal_size = temporal_size
        self.channel_adjust = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity(),
            LayerNorm2d(out_channels)
        )
        self.blocks = nn.ModuleList([
            SpatioTemporalBlock(out_channels, num_heads)
            for _ in range(num_layers)
        ])

    def forward(self, x):  # x: [T, C, H, W]
        B, C, H, W = x.shape
        # assert B == self.temporal_size
        x = self.channel_adjust(x)  # -> [T, C', H, W]
        x = x.unsqueeze(0)  # [1, T, C, H, W]
        for block in self.blocks:
            x = block(x)
        return x.squeeze(0)  # [T, C', H, W]
