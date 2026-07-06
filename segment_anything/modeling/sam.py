
import torch
from torch import nn
from torch.nn import functional as F
from icecream import ic
import matplotlib.pyplot as plt
from typing import Any, Dict, List, Tuple

from .image_encoder import ImageEncoderViT
from .mask_decoder import MaskDecoder
from .prompt_encoder import PromptEncoder
from .timesformer import TimeSformer
# import timesformer


class Sam(nn.Module):
    mask_threshold: float = 0.0
    image_format: str = "RGB"

    def __init__(
        self,
        image_encoder: ImageEncoderViT,
        prompt_encoder: PromptEncoder,
        mask_decoder: MaskDecoder,
        timesformer: TimeSformer,
        pixel_mean: List[float] = [123.675, 116.28, 103.53],
        pixel_std: List[float] = [58.395, 57.12, 57.375],
    ) -> None:

        super().__init__()
        self.image_encoder = image_encoder  # 图像特征提取
        self.prompt_encoder = prompt_encoder    # 提示信息编码
        self.mask_decoder = mask_decoder    # 掩码生成
        self.timesformer = timesformer  # 时间序列处理
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(512, 256, 1),  # 注意：放在模型 init 里
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
        )   # 特征融合卷积
        # register_buffer: 注册为模型缓冲区，不参与梯度更新但会保存到状态字典
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

    @property
    def device(self) -> Any:
        return self.pixel_mean.device

    def forward(self, batched_input, multimask_output, image_size):
        if isinstance(batched_input, list):
            outputs = self.forward_test(batched_input, multimask_output)
        else:
            outputs = self.forward_train(batched_input, multimask_output, image_size)
        return outputs

    def forward_train(self, batched_input, multimask_output, image_size):
        input_images = self.preprocess_video_frames(batched_input)
        image_embeddings = self.image_encoder(input_images)  #处理每一帧的空间特征
        # print('img',image_embeddings.shape)

        temporal_embedding = self.timesformer(image_embeddings) #使用timesformer处理时序特征

        # plt.imshow(temporal_embedding[0, 0].detach().cpu().numpy(), cmap='viridis')
        # plt.title("TimeSformer output channel 0")
        # plt.colorbar()
        # plt.show()

        fused = torch.cat([image_embeddings, temporal_embedding], dim=1)  #融合特征
        fused_embeddings = self.fusion_conv(fused)
        # fused_embeddings = image_embeddings + temporal_embedding#SAMed编码器提取到的空间特征和timesformer提取到的时序特征进行信息融合
        sparse_embeddings, dense_embeddings = self.prompt_encoder(  # 提示编码
            points=None, boxes=None, masks=None
        )
        low_res_masks, iou_predictions = self.mask_decoder(     # 掩码解码
            image_embeddings=image_embeddings,
            # image_embeddings=temporal_embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output
        )
        masks = self.postprocess_masks(
            low_res_masks,
            input_size=(image_size, image_size),
            original_size=(image_size, image_size)
        )
        outputs = {
            'masks': masks,
            'iou_predictions': iou_predictions,
            'low_res_logits': low_res_masks
        }
        return outputs

    @torch.no_grad()
    def forward_test(
        self,
        batched_input: List[Dict[str, Any]],
        multimask_output: bool,
    ) -> List[Dict[str, torch.Tensor]]:

        input_images = torch.stack([self.preprocess(x["image"]) for x in batched_input], dim=0)
        image_embeddings = self.image_encoder(input_images)

        temporal_embeddings = self.timesformer(image_embeddings)

        outputs = []
        for image_record, curr_embedding in zip(batched_input, image_embeddings):
            if "point_coords" in image_record:
                points = (image_record["point_coords"], image_record["point_labels"])
            else:
                points = None
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=points,
                boxes=image_record.get("boxes", None),
                masks=image_record.get("mask_inputs", None),
            )

            # fused_embeddings = temporal_embeddings + image_embeddings
            # fused_embeddings = torch.cat([curr_embedding, temporal_embeddings], dim=-1)
            fused = torch.cat([image_embeddings, temporal_embeddings], dim=1)  # 融合特征
            # fused_embeddings = nn.Conv2d(512,256,1)(fused)
            fused_embeddings = self.fusion_conv(fused)

            low_res_masks, iou_predictions = self.mask_decoder(
                image_embeddings=image_embeddings.unsqueeze(0),
                # image_embeddings=temporal_embeddings.unsqueeze(0),
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )
            masks = self.postprocess_masks(
                low_res_masks,
                input_size=image_record["image"].shape[-2:],
                original_size=image_record["original_size"],
            )
            masks = masks > self.mask_threshold
            outputs.append(
                {
                    "masks": masks,
                    "iou_predictions": iou_predictions,
                    "low_res_logits": low_res_masks,
                }
            )
        return outputs

    def preprocess_video_frames(self, batched_input: List[torch.Tensor]) -> torch.Tensor:

        # 假设 batched_input 已经是连续的8帧图像，形状应为 [8, 3, H, W]
        frames = torch.stack([self.preprocess(x) for x in batched_input], dim=0)
        return frames

    def postprocess_masks(
        self,
        masks: torch.Tensor,    # 模型输出的低分辨率掩码
        input_size: Tuple[int, ...],    # 模型输入尺寸
        original_size: Tuple[int, ...],     # 原始图像尺寸
    ) -> torch.Tensor:

        masks = F.interpolate(
            masks,
            (self.image_encoder.img_size, self.image_encoder.img_size),
            mode="bilinear",    # 双线性插值
            align_corners=False,    # 使用现代插值方式，避免边缘 artifacts
        )
        masks = masks[..., : input_size[0], : input_size[1]]
        masks = F.interpolate(masks, original_size, mode="bilinear", align_corners=False)
        return masks

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize pixel values and pad to a square input."""
        # Normalize colors
        x = (x - self.pixel_mean) / self.pixel_std

        # Pad
        h, w = x.shape[-2:]
        padh = self.image_encoder.img_size - h
        padw = self.image_encoder.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x