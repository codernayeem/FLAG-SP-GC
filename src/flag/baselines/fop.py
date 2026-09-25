"""FOP model and orthogonal projection loss, vendored from the organisers' baseline.

Source: https://github.com/SwapnilKhandoker101/FLAG_2027 (retrieval_model.py, main.py), which follows
https://github.com/msaadsaeed/FOP (Saeed et al., "Fusion and Orthogonal Projection for Improved
Face-Voice Association", ICASSP 2022).

Changes from the source, none of which alter the maths:
- removed hard-coded `.cuda()` calls so the model runs on CPU or GPU;
- `dim_embed` and `fusion` are constructor arguments instead of a global FLAGS object;
- the OPL device follows the input tensor.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForwardBlock(nn.Module):
    def __init__(self, input_dim: int = 128, output_dim: int = 128, p_val: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(p=p_val),
        )

    def forward(self, x):
        return self.block(x)


class GatedFusion(nn.Module):
    def __init__(self, embed_dim_in: int, mid_att_dim: int, emb_dim_out: int):
        super().__init__()
        self.linear_face = nn.Sequential()
        self.linear_voice = nn.Sequential()
        self.final_transform = nn.Sequential()
        self.attention = nn.Sequential(
            ForwardBlock(embed_dim_in * 2, mid_att_dim), nn.Linear(mid_att_dim, emb_dim_out)
        )

    def forward(self, face, voice):
        att = torch.sigmoid(self.attention(torch.cat((face, voice), dim=1)))
        face_t = torch.tanh(self.linear_face(face))
        voice_t = torch.tanh(self.linear_voice(voice))
        out = self.final_transform(face_t * att + (1.0 - att) * voice_t)
        return out, face_t, voice_t


class LinearWeightedAvg(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight1 = nn.Parameter(torch.rand(1))
        self.weight2 = nn.Parameter(torch.rand(1))

    def forward(self, face, voice):
        return self.weight1 * face + self.weight2 * voice, face, voice


def make_fc_1d(f_in: int, f_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(f_in, f_out), nn.BatchNorm1d(f_out), nn.ReLU(inplace=True), nn.Dropout(p=0.5)
    )


class EmbedBranch(nn.Module):
    def __init__(self, feat_dim: int, embedding_dim: int):
        super().__init__()
        self.fc1 = make_fc_1d(feat_dim, embedding_dim)

    def forward(self, x):
        return F.normalize(self.fc1(x))


class FOP(nn.Module):
    def __init__(
        self,
        face_dim: int,
        voice_dim: int,
        n_class: int,
        dim_embed: int = 128,
        fusion: str = "gated",
    ):
        super().__init__()
        self.voice_branch = EmbedBranch(voice_dim, dim_embed)
        self.face_branch = EmbedBranch(face_dim, dim_embed)
        if fusion == "linear":
            self.fusion_layer = LinearWeightedAvg()
        elif fusion == "gated":
            self.fusion_layer = GatedFusion(dim_embed, 128, dim_embed)
        else:
            raise ValueError(f"unknown fusion {fusion!r}")
        self.fusion = fusion
        self.logits_layer = nn.Linear(dim_embed, n_class)

    def forward(self, faces, voices):
        voices = self.voice_branch(voices)
        faces = self.face_branch(faces)
        feats, faces, voices = self.fusion_layer(faces, voices)
        return [feats, self.logits_layer(feats)], faces, voices

    def trainable_parameters(self):
        """Same parameter groups the organisers pass to Adam."""
        groups = [
            {"params": self.face_branch.fc1.parameters()},
            {"params": self.voice_branch.fc1.parameters()},
            {"params": self.logits_layer.parameters()},
        ]
        if self.fusion == "gated":
            groups.append({"params": self.fusion_layer.attention.parameters()})
        else:
            groups += [{"params": self.fusion_layer.weight1}, {"params": self.fusion_layer.weight2}]
        return groups


def init_weights(m: nn.Module) -> None:
    if type(m) is nn.Linear:
        nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)


class OrthogonalProjectionLoss(nn.Module):
    def forward(self, features, labels):
        features = F.normalize(features, p=2, dim=1)
        labels = labels[:, None]
        mask = torch.eq(labels, labels.t())
        eye = torch.eye(mask.shape[0], mask.shape[1], dtype=torch.bool, device=features.device)
        mask_pos = mask.masked_fill(eye, 0).float()
        mask_neg = (~mask).float()
        dot = features @ features.t()
        pos_mean = (mask_pos * dot).sum() / (mask_pos.sum() + 1e-6)
        neg_mean = torch.abs(mask_neg * dot).sum() / (mask_neg.sum() + 1e-6)
        return (1.0 - pos_mean) + 0.7 * neg_mean, pos_mean, neg_mean
