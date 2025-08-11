import torch
import torch.nn as nn
from models.layers import *  # 导入 Layer 和 SeqToANNContainer

class VGGSNN(nn.Module):
    def __init__(self, time_steps=4):
        super(VGGSNN, self).__init__()
        self.time_steps = time_steps  # 时间步长
        pool = SeqToANNContainer(nn.AvgPool2d(2))  # 使用平均池化层
        self.features = nn.Sequential(
            Layer(3, 64, 3, 1, 1),  # 输入通道数为 3，匹配 CIFAR-10 的 RGB 图像
            Layer(64, 128, 3, 1, 1),
            pool,
            Layer(128, 256, 3, 1, 1),
            Layer(256, 256, 3, 1, 1),
            pool,
            Layer(256, 512, 3, 1, 1),
            Layer(512, 512, 3, 1, 1),
            pool,
            Layer(512, 512, 3, 1, 1),
            Layer(512, 512, 3, 1, 1),
            pool,
        )
        W = int(32 / 2 / 2 / 2 / 2)  # CIFAR-10 的图像大小为 32x32，经过 4 次池化后的大小
        self.classifier = SeqToANNContainer(nn.Linear(512 * W * W, 10))  # 全连接层输出 10 类

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, input):  # [22, 3, 32, 32]
        # 扩展时间步长维度
        input = add_dimention(input, self.time_steps)  # [22, time_steps, 3, 32, 32]
        x = self.features(input)  # 经过特征提取层
        x = torch.flatten(x, 2)  # 展平特征图
        x = self.classifier(x)  # 经过全连接层
        return x


class VGGSNNwoAP(nn.Module):
    def __init__(self, time_steps=4):
        super(VGGSNNwoAP, self).__init__()
        self.time_steps = time_steps  # 时间步长
        self.features = nn.Sequential(
            Layer(3, 64, 3, 1, 1),  # 输入通道数为 3，匹配 CIFAR-10 的 RGB 图像
            Layer(64, 128, 3, 2, 1),  # 使用 stride=2 代替池化层
            Layer(128, 256, 3, 1, 1),
            Layer(256, 256, 3, 2, 1),  # 使用 stride=2 代替池化层
            Layer(256, 512, 3, 1, 1),
            Layer(512, 512, 3, 2, 1),  # 使用 stride=2 代替池化层
            Layer(512, 512, 3, 1, 1),
            Layer(512, 512, 3, 2, 1),  # 使用 stride=2 代替池化层
        )
        W = int(32 / 2 / 2 / 2 / 2)  # CIFAR-10 的图像大小为 32x32，经过 4 次 stride=2 后的大小
        self.classifier = SeqToANNContainer(nn.Linear(512 * W * W, 10))  # 全连接层输出 10 类

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, input):  # [22, 3, 32, 32]
        # 扩展时间步长维度
        input = add_dimention(input, self.time_steps)  # [22, time_steps, 3, 32, 32]
        x = self.features(input)  # 经过特征提取层
        x = torch.flatten(x, 2)  # 展平特征图
        x = self.classifier(x)  # 经过全连接层
        return x


if __name__ == '__main__':
    model = VGGSNNwoAP(time_steps=4)
    x = torch.randn(22, 3, 32, 32)  # 模拟输入数据 (batch_size=22, channels=3, height=32, width=32)
    output = model(x)
    print(output.shape)  # 应该输出 torch.Size([22, 4, 10])