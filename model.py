import torch
import torch.nn as nn
import torchvision
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights

class ML_MC_CNN_fast(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, stride=2, padding=1)  # ↓ spatial & channels
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(128, num_classes)
    def forward(self,x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = self.pool(x).flatten(1)
        return torch.sigmoid(self.fc(x))

class ML_MC_CNN_fast_v2(nn.Module): #baseline model
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(0.3)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)  # logits only; loss will apply sigmoid/logits

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_pos=0, gamma_neg=4, clip=0.05, eps=1e-8):
        super(AsymmetricLoss, self).__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        x_sigmoid = torch.sigmoid(logits)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        # optional clip
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # asym focusing
        loss_pos = targets * torch.log(xs_pos.clamp(min=self.eps)) * ((1 - xs_pos) ** self.gamma_pos)
        loss_neg = (1 - targets) * torch.log(xs_neg.clamp(min=self.eps)) * (xs_pos ** self.gamma_neg)

        loss = - (loss_pos + loss_neg)
        return loss.mean()


def moment_exchange(features, labels, alpha=1.0):
    B, C, H, W = features.size()
    perm = torch.randperm(B, device=features.device)
    f2, y2 = features[perm], labels[perm]

    mu1 = features.mean(dim=(2,3), keepdim=True)
    mu2 = f2.mean(dim=(2,3), keepdim=True)
    std1 = features.std(dim=(2,3), keepdim=True)
    std2 = f2.std(dim=(2,3), keepdim=True)

    std1 = torch.clamp(std1, min=1e-3)
    std2 = torch.clamp(std2, min=1e-3)

    lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(features.device)
    lam = lam.clamp(min=0.2, max=0.8).view(B, 1, 1, 1)

    normed = (features - mu1) / std1
    mixed = std2 * normed + mu2
    features_moex = lam * features + (1 - lam) * mixed
    features_moex = torch.nan_to_num(features_moex, nan=0.0, posinf=1.0, neginf=-1.0)

    labels_moex = lam.view(B, 1) * labels + (1 - lam.view(B, 1)) * y2
    return features_moex, labels_moex

    
class ML_MC_CNN_MoEx(nn.Module):
    def __init__(self, num_classes, use_moex=True):
        super().__init__()
        self.use_moex = use_moex
        self.conv1 = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1),
                                   nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1),
                                   nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1),
                                   nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1),
                                   nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.dropout = nn.Dropout(0.3)
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x, labels=None):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        if self.use_moex and self.training and labels is not None:
            x, labels = moment_exchange(x, labels)

        x = self.conv4(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        logits = self.fc(x)

        # during training we need both logits and mixed labels,
        # during evaluation we only need logits
        if self.training:
            return logits, labels
        else:
            return logits

class ML_MC_CNN_fast_MM(nn.Module):
    """
    Baseline CNN with Manifold Mixup for data augmentation.
    Most works choose a random hidden block each iteration.
    """

    def __init__(self, num_classes, apply_mm=True, alpha=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.apply_mm = apply_mm         # toggle Mixup
        self.alpha = alpha

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(0.3)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    # ------------------------------------------------------------------
    # Manifold-mixup helper ------------------------------------------------
    def manifold_mixup(self, features, labels):
        """
        features: [B, C, H, W]
        labels:   [B, num_classes]
        """
        B = features.size(0)
        perm = torch.randperm(B, device=features.device)
        f2 = features[perm]
        y2 = labels[perm]

        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((B,)).to(features.device)
        lam = lam.view(B, 1, 1, 1)           # broadcast to feature shape
        lam_lbl = lam.view(B, 1)

        mixed_feat = lam * features + (1 - lam) * f2
        mixed_lbl  = lam_lbl * labels + (1 - lam_lbl) * y2
        return mixed_feat, mixed_lbl
    # ------------------------------------------------------------------

    def forward(self, x, labels=None):
        # choose a random layer to apply manifold mixup
        layer_to_mix = None
        if self.training and self.apply_mm and labels is not None:
            layer_to_mix = torch.randint(0, 4, (1,)).item()  # 0→conv1,1→conv2,2→conv3,3→conv4

        x = self.conv1(x)
        if layer_to_mix == 0:
            x, labels = self.manifold_mixup(x, labels)

        x = self.conv2(x)
        if layer_to_mix == 1:
            x, labels = self.manifold_mixup(x, labels)

        x = self.conv3(x)
        if layer_to_mix == 2:
            x, labels = self.manifold_mixup(x, labels)

        x = self.conv4(x)
        if layer_to_mix == 3:
            x, labels = self.manifold_mixup(x, labels)

        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        logits = self.fc(x)

        # During training return mixed labels so loss uses them;
        # inference returns logits only.
        if self.training and self.apply_mm and labels is not None:
            return logits, labels
        else:
            return logits
            

def moment_exchange_tokens(tokens, labels, alpha=1.0):
    """
    tokens: [B, N, D]  (e.g. ViT patch tokens)
    labels: [B, num_classes]  (float, multi-label)
    """
    B, N, D = tokens.size()

    # random pairing
    perm = torch.randperm(B, device=tokens.device)
    t2 = tokens[perm]
    y2 = labels[perm]

    # moments over token dimension
    mu1  = tokens.mean(dim=1, keepdim=True)   # [B, 1, D]
    mu2  = t2.mean(dim=1, keepdim=True)
    std1 = tokens.std(dim=1, keepdim=True) + 1e-5
    std2 = t2.std(dim=1, keepdim=True) + 1e-5

    # mix ratio
    lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(tokens.device)
    lam_feat = lam.view(B, 1, 1)  # for features
    lam_lbl  = lam.view(B, 1)     # for labels

    # normalize + substitute moments
    normed  = (tokens - mu1) / std1
    mixed   = std2 * normed + mu2

    # interpolate original and exchanged
    tokens_moex = lam_feat * tokens + (1 - lam_feat) * mixed
    labels_moex = lam_lbl * labels + (1 - lam_lbl) * y2

    return tokens_moex, labels_moex

class MoExViT(nn.Module):
    def __init__(self, num_classes, alpha=1.0, use_moex=True):
        super().__init__()
        self.use_moex = use_moex
        self.alpha = alpha

        # base ViT
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        
        # replace head for your task (logits, no sigmoid)
        in_features = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Linear(in_features, num_classes)

    def forward(self, x, labels=None):
        """
        x: images [B, 3, 224, 224]
        labels: [B, num_classes] (float) when training with MoEx
        """
        B = x.size(0)

        # --- replicate torchvision ViT forward but with MoEx hook ---

        # 1) patch embedding + cls token + pos embedding
        x = self.vit._process_input(x)              # [B, N, D]
        cls_token = self.vit.class_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)        # [B, 1+N, D]

        x = x + self.vit.encoder.pos_embedding
        x = self.vit.encoder.dropout(x)

        # 2) apply MoEx on patch tokens only (keep CLS token separate)
        if self.use_moex and self.training and labels is not None:
            cls_tok, patch_tokens = x[:, :1, :], x[:, 1:, :]
            patch_tokens, labels = moment_exchange_tokens(patch_tokens, labels, alpha=self.alpha)
            x = torch.cat([cls_tok, patch_tokens], dim=1)

        # 3) transformer encoder
        x = self.vit.encoder.layers(x)
        x = self.vit.encoder.ln(x)          # [B, 1+N, D]

        # 4) classification head on CLS
        cls_out = x[:, 0]
        logits = self.vit.heads(cls_out)

        if self.training and self.use_moex and labels is not None:
            return logits, labels   # use mixed labels in loss
        else:
            return logits           # plain logits for eval

def manifold_mixup_tokens(tokens, labels, alpha=1.0):
    """
    Standard manifold mixup in token space.

    tokens: [B, N, D]  (e.g. ViT patch tokens)
    labels: [B, num_classes] (float, multi-label)
    """
    B, N, D = tokens.size()

    # random pairing within batch
    perm = torch.randperm(B, device=tokens.device)
    t2 = tokens[perm]
    y2 = labels[perm]

    # mix coefficient λ ~ Beta(α, α)
    lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(tokens.device)
    lam_feat = lam.view(B, 1, 1)  # for tokens
    lam_lbl  = lam.view(B, 1)     # for labels

    tokens_mix = lam_feat * tokens + (1 - lam_feat) * t2
    labels_mix = lam_lbl * labels + (1 - lam_lbl) * y2

    return tokens_mix, labels_mix

class MoExManifoldViT(nn.Module):
    def __init__(
        self,
        num_classes,
        use_moex=True,
        use_manifold=True,
        alpha_moex=1.0,
        alpha_manifold=1.0,
    ):
        super().__init__()
        self.use_moex = use_moex
        self.use_manifold = use_manifold
        self.alpha_moex = alpha_moex
        self.alpha_manifold = alpha_manifold

        # base ViT
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)

        # replace classification head (logits only)
        in_features = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Linear(in_features, num_classes)

    def forward(self, x, labels=None):
        """
        x: [B, 3, 224, 224]
        labels: [B, num_classes] float (only needed in training)
        """
        B = x.size(0)

        # --- patch embedding + CLS + pos enc (torchvision style) ---
        x = self.vit._process_input(x)              # [B, N, D] patch tokens
        cls_token = self.vit.class_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat((cls_token, x), dim=1)        # [B, 1+N, D]

        x = x + self.vit.encoder.pos_embedding
        x = self.vit.encoder.dropout(x)

        # --- MoEx + Manifold Mixup on patch tokens only ---
        if self.training and labels is not None and (self.use_moex or self.use_manifold):
            cls_tok, patch_tokens = x[:, :1, :], x[:, 1:, :]

            # Option 1: apply both sequentially
            if self.use_moex:
                patch_tokens, labels = moment_exchange_tokens(
                    patch_tokens, labels, alpha=self.alpha_moex
                )
            if self.use_manifold:
                patch_tokens, labels = manifold_mixup_tokens(
                    patch_tokens, labels, alpha=self.alpha_manifold
                )

            # Option 2 (alternative): randomly choose one per batch
            # if self.use_moex and self.use_manifold:
            #     if torch.rand(1).item() < 0.5:
            #         patch_tokens, labels = moment_exchange_tokens(patch_tokens, labels, self.alpha_moex)
            #     else:
            #         patch_tokens, labels = manifold_mixup_tokens(patch_tokens, labels, self.alpha_manifold)
            # elif self.use_moex:
            #     patch_tokens, labels = moment_exchange_tokens(patch_tokens, labels, self.alpha_moex)
            # elif self.use_manifold:
            #     patch_tokens, labels = manifold_mixup_tokens(patch_tokens, labels, self.alpha_manifold)

            x = torch.cat([cls_tok, patch_tokens], dim=1)

        # --- transformer encoder ---
        x = self.vit.encoder.layers(x)
        x = self.vit.encoder.ln(x)

        # --- CLS head ---
        cls_out = x[:, 0]
        logits = self.vit.heads(cls_out)

        if self.training and labels is not None and (self.use_moex or self.use_manifold):
            return logits, labels
        else:
            return logits

class ManifoldViT(nn.Module):
    def __init__(self, num_classes, alpha=1.0, use_manifold=True):
        super().__init__()
        self.use_manifold = use_manifold
        self.alpha = alpha

        # base ViT
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)

        # replace head for your task (logits, no sigmoid)
        in_features = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Linear(in_features, num_classes)

    def forward(self, x, labels=None):
        """
        x: images [B, 3, 224, 224]
        labels: [B, num_classes] (float) when training with Manifold Mixup
        """
        B = x.size(0)

        # 1) patch embedding
        x = self.vit._process_input(x)  # [B, N, D]

        # 2) class token (cls_token vs class_token depending on torchvision version)
        cls_param = getattr(self.vit, "cls_token", getattr(self.vit, "class_token"))
        cls_token = cls_param.expand(B, -1, -1)  # [B, 1, D]

        x = torch.cat((cls_token, x), dim=1)  # [B, 1+N, D]

        # 3) add pos embedding + dropout
        x = x + self.vit.encoder.pos_embedding
        x = self.vit.encoder.dropout(x)

        # 4) manifold mixup on patch tokens only
        if self.use_manifold and self.training and labels is not None:
            cls_tok, patch_tokens = x[:, :1, :], x[:, 1:, :]
            patch_tokens, labels = manifold_mixup_tokens(
                patch_tokens, labels, alpha=self.alpha
            )
            x = torch.cat([cls_tok, patch_tokens], dim=1)

        # 5) transformer encoder
        x = self.vit.encoder.layers(x)
        x = self.vit.encoder.ln(x)  # [B, 1+N, D]

        # 6) classification head on CLS
        cls_out = x[:, 0]
        logits = self.vit.heads(cls_out)

        # training: return logits + mixed labels
        if self.training and self.use_manifold and labels is not None:
            return logits, labels
        # eval: return logits only
        else:
            return logits