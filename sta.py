import torch
import torch.nn as nn


class ST_Att(nn.Module):
    def __init__(
        self,
        T,
        C,
        num_heads=8,
        dropout=0.1
    ):
        super(ST_Att, self).__init__()

        self.T = T
        self.C = C
        spatial_dim = T * C      # for spatial sequence (HW, TC)
        temporal_dim = C         # for temporal sequence (T, C)

        self.temporal_pool = nn.AdaptiveAvgPool2d(1)


        self.norm_s1 = nn.LayerNorm(spatial_dim)
        self.norm_t1 = nn.LayerNorm(temporal_dim)

        self.norm_s2 = nn.LayerNorm(spatial_dim)
        self.norm_t2 = nn.LayerNorm(spatial_dim)

        # -------------------------------
        self.spatial_msa = nn.MultiheadAttention(
            embed_dim=spatial_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )


        self.temporal_msa = nn.MultiheadAttention(
            embed_dim=temporal_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.spatial_mca = nn.MultiheadAttention(
            embed_dim=spatial_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.temporal_mca = nn.MultiheadAttention(
            embed_dim=spatial_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.fuse = nn.Conv2d(
            in_channels=2 * spatial_dim,
            out_channels=spatial_dim,
            kernel_size=1
        )

    def forward(self, x):
        """
        x: (B,T,C,H,W)
        """
        B, T, C, H, W = x.shape

        f_s = (
            x.permute(0, 3, 4, 1, 2)   # B,H,W,T,C
             .reshape(B, H * W, T * C)
        )

        x_t = x.reshape(B * T, C, H, W)
        x_t = self.temporal_pool(x_t)          # (B*T,C,1,1)
        f_t = x_t.view(B, T, C)                # (B,T,C)

        s_norm = self.norm_s1(f_s)

        s_out, _ = self.spatial_msa(
            query=s_norm,
            key=s_norm,
            value=s_norm
        )

        f_s_ = f_s + s_out

        t_norm = self.norm_t1(f_t)

        t_out, _ = self.temporal_msa(
            query=t_norm,
            key=t_norm,
            value=t_norm
        )

        f_t_ = f_t + t_out

        f_t_align = (
            f_t_
            .unsqueeze(1)                 # (B,1,T,C)
            .repeat(1, H * W, 1, 1)       # (B,HW,T,C)
            .reshape(B, H * W, T * C)
        )

        s_q = self.norm_s2(f_s_)

        s_cross, _ = self.spatial_mca(
            query=s_q,
            key=f_t_align,
            value=f_t_align
        )

        f_s_hat = f_s_ + s_cross

        t_q = self.norm_t2(f_t_align)

        t_cross, _ = self.temporal_mca(
            query=t_q,
            key=f_s_,
            value=f_s_
        )

        f_t_hat = f_t_align + t_cross

        fuse = torch.cat(
            [f_s_hat, f_t_hat],
            dim=-1
        )

        fuse = (
            fuse
            .reshape(B, H, W, 2 * T * C)
            .permute(0, 3, 1, 2)
        )
        out = self.fuse(fuse)

        return out
