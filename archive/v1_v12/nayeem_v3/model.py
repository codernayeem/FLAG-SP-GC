import torch
import torch.nn as nn
import torch.nn.functional as F


def make_fc_1d(f_in, f_out, dropout=0.5):
    return nn.Sequential(
        nn.Linear(f_in, f_out),
        nn.BatchNorm1d(f_out),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
    )


class ForwardBlock(nn.Module):
    def __init__(self, input_dim=128, output_dim=128, p_val=0.0):
        super(ForwardBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=p_val),
        )

    def forward(self, x):
        return self.block(x)


class LinearWeightedAvg(nn.Module):
    def __init__(self, face_feat_dim=128, voice_feat_dim=128):
        super(LinearWeightedAvg, self).__init__()
        self.weight1 = nn.Parameter(torch.rand(1))
        self.weight2 = nn.Parameter(torch.rand(1))

    def forward(self, face_feat, voice_feat):
        out = self.weight1 * face_feat + self.weight2 * voice_feat
        return out, face_feat, voice_feat


class GatedFusion(nn.Module):
    def __init__(self, face_input_dim, voice_input_dim, embed_dim_in, mid_att_dim=128, emb_dim_out=128):
        super(GatedFusion, self).__init__()
        self.linear_face = nn.Sequential()
        self.linear_voice = nn.Sequential()
        self.final_transform = nn.Sequential()
        self.attention = nn.Sequential(
            ForwardBlock(embed_dim_in * 2, mid_att_dim),
            nn.Linear(mid_att_dim, emb_dim_out),
        )

    def forward(self, face_input, voice_input):
        concat = torch.cat((face_input, voice_input), dim=1)
        attention_out = torch.sigmoid(self.attention(concat))
        face_trans = torch.tanh(self.linear_face(face_input))
        voice_trans = torch.tanh(self.linear_voice(voice_input))

        out = face_trans * attention_out + (1.0 - attention_out) * voice_trans
        out = self.final_transform(out)
        return out, face_trans, voice_trans


class EmbedBranch(nn.Module):
    def __init__(self, feat_dim, embedding_dim, dropout=0.5):
        super(EmbedBranch, self).__init__()
        self.fc1 = make_fc_1d(feat_dim, embedding_dim, dropout=dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.normalize(x, p=2, dim=1)
        return x


class FOP(nn.Module):
    """
    Fusion and Orthogonal Projection (FOP) Architecture for Face-Voice Association.
    Paper: Saeed et al., ICASSP 2022
    """
    def __init__(self, face_feat_dim=4096, voice_feat_dim=192, dim_embed=128, n_class=70, fusion="gated", dropout=0.5):
        super(FOP, self).__init__()
        self.face_feat_dim = face_feat_dim
        self.voice_feat_dim = voice_feat_dim
        self.dim_embed = dim_embed
        self.n_class = n_class
        self.fusion_type = fusion

        self.face_branch = EmbedBranch(face_feat_dim, dim_embed, dropout=dropout)
        self.voice_branch = EmbedBranch(voice_feat_dim, dim_embed, dropout=dropout)

        if fusion == "linear":
            self.fusion_layer = LinearWeightedAvg(dim_embed, dim_embed)
        elif fusion == "gated":
            self.fusion_layer = GatedFusion(
                face_input_dim=face_feat_dim,
                voice_input_dim=voice_feat_dim,
                embed_dim_in=dim_embed,
                mid_att_dim=128,
                emb_dim_out=dim_embed,
            )
        else:
            raise ValueError(f"Unknown fusion type: {fusion}")

        self.logits_layer = nn.Linear(dim_embed, n_class)

    def forward(self, faces, voices):
        voice_embeds = self.voice_branch(voices)
        face_embeds = self.face_branch(faces)
        fused_feats, face_trans, voice_trans = self.fusion_layer(face_embeds, voice_embeds)
        logits = self.logits_layer(fused_feats)
        return [fused_feats, logits], face_trans, voice_trans

    def get_embeddings(self, faces, voices):
        """Extract L2-normalized face and voice branch embeddings for distance/similarity scoring."""
        voice_embeds = self.voice_branch(voices)
        face_embeds = self.face_branch(faces)
        if self.fusion_type == "gated":
            _, face_trans, voice_trans = self.fusion_layer(face_embeds, voice_embeds)
            return face_trans, voice_trans
        return face_embeds, voice_embeds
