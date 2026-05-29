# 파일 이름: feature_extractor.py
import torch
import torch.nn as nn
import timm

class OneLayerViT(nn.Module):
    """ 1-layer ViT (patch16-224) - timm pre-trained weights """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        pretrained: bool = True,
        vit_ckpt: str = "vit_base_patch16_224"
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            activation="gelu", batch_first=True, norm_first=True # Use norm_first for timm compatibility
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(embed_dim) # Add final layernorm

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if pretrained:
            self.load_pretrained(vit_ckpt)

    def load_pretrained(self, vit_ckpt: str):
        vit = timm.create_model(vit_ckpt, pretrained=True)
        vit.eval()
        with torch.no_grad():
            self.patch_embed.weight.copy_(vit.patch_embed.proj.weight)
            self.patch_embed.bias.copy_(vit.patch_embed.proj.bias)
            self.pos_embed.copy_(vit.pos_embed[:, 1:, :])

            blk = vit.blocks[0]
            self_attn = self.transformer.layers[0].self_attn
            self_attn.in_proj_weight.copy_(blk.attn.qkv.weight)
            self_attn.in_proj_bias.copy_(blk.attn.qkv.bias)
            self_attn.out_proj.weight.copy_(blk.attn.proj.weight)
            self_attn.out_proj.bias.copy_(blk.attn.proj.bias)
            layer = self.transformer.layers[0]
            layer.linear1.weight.copy_(blk.mlp.fc1.weight)
            layer.linear1.bias.copy_(blk.mlp.fc1.bias)
            layer.linear2.weight.copy_(blk.mlp.fc2.weight)
            layer.linear2.bias.copy_(blk.mlp.fc2.bias)
            layer.norm1.weight.copy_(blk.norm1.weight)
            layer.norm1.bias.copy_(blk.norm1.bias)
            layer.norm2.weight.copy_(blk.norm2.weight)
            layer.norm2.bias.copy_(blk.norm2.bias)
            self.norm.weight.copy_(vit.norm.weight)
            self.norm.bias.copy_(vit.norm.bias)

    def forward(self, pixel_values: torch.Tensor):
        x = self.patch_embed(pixel_values)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        x = self.transformer(x)
        x = self.norm(x)
        return x.mean(dim=1) # Return pooled features

def get_feature_extractor(name='1_layer_vit_b_16', pretrained=True):
    # This function can be extended for ablation studies
    if name == '1_layer_vit_b_16':
        return OneLayerViT(vit_ckpt="vit_base_patch16_224", pretrained=pretrained)
    # Add other extractors here for future experiments
    # elif name == '2_layer_vit_b_16':
    #     ...
    else:
        raise ValueError(f"Unknown feature extractor: {name}")