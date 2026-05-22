import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        hidden = max(channels // reduction, 1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attn = self.sigmoid(avg_out + max_out)
        return x * attn

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        attn = self.conv(
            torch.cat([avg_out, max_out], dim=1)
        )
        return x * attn

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x

class DGSF(nn.Module):


    def __init__(
        self,
        channels,
        num_heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.channels = channels
        self.norm_q = nn.LayerNorm(channels)
        self.norm_k = nn.LayerNorm(channels)
        self.norm_v = nn.LayerNorm(channels)

        # MCA
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.cbam = CBAM(channels)

    def forward(self, Fs, Ft):

        B, C, H, W = Fs.shape
        Q = Fs.flatten(2).transpose(1, 2)
        K = Ft.flatten(2).transpose(1, 2)
        V = Ft.flatten(2).transpose(1, 2)

        Q_ln = self.norm_q(Q)
        K_ln = self.norm_k(K)
        V_ln = self.norm_v(V)

        fusion, attn = self.cross_attn(
            query=Q_ln,
            key=K_ln,
            value=V_ln
        )

        fusion = fusion + Q


        fusion = (
            fusion.transpose(1, 2)
                  .reshape(B, C, H, W)
        )

        # ---------------------------------
        # CBAM refine
        # ---------------------------------
        deep = self.cbam(fusion)

        out = Fs + deep

        return out

