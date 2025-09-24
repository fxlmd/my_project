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
            nn.BatchNorm1d(branch1_out),  # 删除 inplace=False（BatchNorm不支持）
            nn.ReLU(inplace=False)
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch2_out, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(branch2_out),  # 删除 inplace=False
            nn.ReLU(inplace=False)
        )
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch3_out, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(branch3_out),  # 删除 inplace=False
            nn.ReLU(inplace=False)
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),  # 删除 inplace=False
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
                nn.BatchNorm1d(out_channels)  # 删除 inplace=False
            )

    def forward(self, x):
        residual = x
        out = self.multi_branch(x)
        
        if self.downsample_pool is not None:
            out = self.downsample_pool(out)
            residual = self.downsample_pool(residual)
        
        if self.downsample_conv is not None:
            residual = self.downsample_conv(residual)
        
        out = out + residual  # 非原地操作，避免梯度报错
        return out


class ResidualMultiBranchCNN(nn.Module):
    def __init__(self, pretrained=False, in_channel=1, out_channel=12):
        super(ResidualMultiBranchCNN, self).__init__()
        if pretrained:
            warnings.warn("Pretrained model is not available for ResidualMultiBranchCNN")
        
        self.layer1 = ResidualMultiBranchLayer(in_channel, 16)
        self.layer2 = ResidualMultiBranchLayer(16, 32, stride=2)
        self.layer3 = ResidualMultiBranchLayer(32, 64)
        self.layer4 = ResidualMultiBranchLayer(64, 128, stride=2)
        
        self.avgpool = nn.AdaptiveMaxPool1d(4)
        self.fc_layers = nn.Sequential(
            nn.Linear(128 * 4, 256),
            nn.ReLU(inplace=False),  # ReLU仍需保留inplace=False，避免原地修改
            nn.Dropout(p=0.5),
            nn.Linear(256, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.5)
        )
        self.fc = nn.Linear(256, out_channel)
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

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        x = self.fc(x)
        return x