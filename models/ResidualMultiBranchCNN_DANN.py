import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

class MultiBranchBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiBranchBlock, self).__init__()
        branch1_out = out_channels // 3
        branch2_out = out_channels // 3
        branch3_out = out_channels - branch1_out - branch2_out
        
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch1_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(branch1_out),
            nn.ReLU(inplace=False)
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch2_out, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(branch2_out),
            nn.ReLU(inplace=False)
        )
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch3_out, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(branch3_out),
            nn.ReLU(inplace=False)
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out = torch.cat([x1, x2, x3], dim=1)
        out = self.fusion(out)
        return out


class ResidualMultiBranchLayer(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualMultiBranchLayer, self).__init__()
        self.multi_branch = MultiBranchBlock(in_channels, out_channels)
        self.downsample_pool = nn.MaxPool1d(kernel_size=2, stride=stride, padding=0) if stride > 1 else None
        self.downsample_conv = None
        if in_channels != out_channels:
            self.downsample_conv = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.multi_branch(x)
        
        if self.downsample_pool is not None:
            out = self.downsample_pool(out)
            residual = self.downsample_pool(residual)
        
        if self.downsample_conv is not None:
            residual = self.downsample_conv(residual)
        
        out = out + residual
        return out


class DomainDiscriminator(nn.Module):
    """领域判别器：区分特征来自源域还是目标域"""
    def __init__(self, input_dim=256):
        super(DomainDiscriminator, self).__init__()
        self.model = nn.Sequential(
            # 特征压缩
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=False),
            
            # 判别层
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=False),
            nn.Dropout(0.5),
            
            # 输出层：二分类（源域=0，目标域=1）
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


class GradientReversalLayer(torch.autograd.Function):
    """梯度反转层：训练时反转流向特征提取器的梯度"""
    @staticmethod
    def forward(ctx, x, alpha=1.0):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 反转梯度方向，实现对抗训练
        return grad_output.neg() * ctx.alpha, None


class ResidualMultiBranchCNN(nn.Module):
    """带领域判别器的残差多分支CNN（DANN架构）"""
    def __init__(self, pretrained=False, in_channel=1, out_channel=12, domain_adversarial=True):
        super(ResidualMultiBranchCNN, self).__init__()
        if pretrained:
            warnings.warn("Pretrained model is not available for ResidualMultiBranchCNN")
        
        # 特征提取器（共享部分）
        self.feature_extractor = nn.Sequential(
            ResidualMultiBranchLayer(in_channel, 16),
            ResidualMultiBranchLayer(16, 32, stride=2),
            ResidualMultiBranchLayer(32, 64),
            ResidualMultiBranchLayer(64, 128, stride=2),
            nn.AdaptiveMaxPool1d(4)
        )
        
        # 特征处理层（用于分类和领域判别）
        self.shared_fc = nn.Sequential(
            nn.Linear(128 * 4, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.5),
            nn.Linear(256, 256),
            nn.ReLU(inplace=False)
        )
        
        # 分类头（源域任务）
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256, out_channel)
        )
        
        # 领域判别器（域适应分支）
        self.domain_adversarial = domain_adversarial
        if domain_adversarial:
            self.domain_discriminator = DomainDiscriminator(input_dim=256)
            self.gradient_reversal = GradientReversalLayer.apply  # 梯度反转层

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, alpha=1.0, get_features=False):
        # 1. 特征提取
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)  # 展平特征
        shared_feat = self.shared_fc(x)  # 共享特征（域不变特征）
        
        # 2. 分类输出
        cls_out = self.classifier(shared_feat)
        
        # 3. 领域判别输出（仅训练时使用）
        domain_out = None
        if self.domain_adversarial and self.training:
            # 通过梯度反转层传递特征，实现对抗训练
            reversed_feat = self.gradient_reversal(shared_feat, alpha)
            domain_out = self.domain_discriminator(reversed_feat)
        
        # 按需返回特征（用于分析或可视化）
        if get_features:
            return cls_out, domain_out, shared_feat
        return cls_out, domain_out
