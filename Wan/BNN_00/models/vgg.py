import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomVGG(nn.Module):
    def __init__(self, num_classes=10, init_weights=True):
        super(CustomVGG, self).__init__()

        # Convolutional Block 1
        # Input: 3x32x32
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1), # 128C3 -> 128x32x32
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # Convolutional Block 2
        # Input: 128x32x32
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1), # 128*256*3*3 -> 256x32x32
            nn.MaxPool2d(kernel_size=2, stride=2),        # MP -> 256x16x16
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # Convolutional Block 3
        # Input: 256x16x16
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1), # 256*256*3*3 -> 256x16x16
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # Convolutional Block 4
        # Input: 256x16x16
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1), # 256*512*3*3 -> 512x16x16
            nn.MaxPool2d(kernel_size=2, stride=2),        # MP -> 512x8x8
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        # Convolutional Block 5
        # Input: 512x8x8
        self.conv_block5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # 512*512*3*3 -> 512x8x8
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        # Convolutional Block 6
        # Input: 512x8x8
        self.conv_block6 = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=3, padding=1),# 512*1024*3*3 -> 1024x8x8
            nn.MaxPool2d(kernel_size=2, stride=2),        # MP -> 1024x4x4
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )

        # Classifier (Fully Connected Layers)
        # Input features after flattening: 1024 * 4 * 4 = 16384
        self.classifier = nn.Sequential(
            nn.Linear(1024 * 4 * 4, 1024), # FC(1024)
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),

            nn.Linear(1024, 1024),         # FC(1024)
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),

            nn.Linear(1024, num_classes)   # FC(10)
        )

        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.conv_block5(x)
        x = self.conv_block6(x)

        x = torch.flatten(x, 1) # Flatten all dimensions except batch
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01) # Typical for VGG FC layers
                nn.init.constant_(m.bias, 0)

def vgg0(num_classes=10, **kwargs):
    """
    Instantiates the CustomVGG model for CIFAR-10.
    The **kwargs is to maintain interface compatibility with the original
    resnet18(pretrained=False, progress=True, **kwargs) structure,
    although pretrained and progress are not used here.
    """
    return CustomVGG(num_classes=num_classes, init_weights=True)


if __name__ == '__main__':
    # 实例化新的 CustomVGG 模型
    # 这个实例化方式与您原始代码中的 resnet18(num_classes=10) 保持一致
    model = vgg0(num_classes=10)
    
    # print("CustomVGG Model Structure:")
    # print(model)

    # # 测试模型
    # print("\nTesting CustomVGG with random input (batch_size=2, channels=3, height=32, width=32):")
    # try:
    #     x = torch.rand(2, 3, 32, 32) # CIFAR-10 like input
    #     y = model(x)
    #     print("Input shape:", x.shape)
    #     print("Output shape:", y.shape)
    #     if y.shape == torch.Size([2, 10]):
    #         print("Test PASSED: Output shape is correct.")
    #     else:
    #         print(f"Test FAILED: Expected output shape torch.Size([2, 10]), but got {y.shape}")
    # except Exception as e:
    #     print(f"An error occurred during model testing: {e}")
    #     import traceback
    #     traceback.print_exc()
