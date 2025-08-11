import torch
import torchvision
import time
import openpyxl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torch.nn.functional as F
import math
import subprocess
from ptflops import get_model_complexity_info
from torchinfo import summary
 
 
__all__ = ['ResNet50', 'ResNet101','ResNet152']
 
def Conv1(in_planes, places, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels=in_planes,out_channels=places,kernel_size=3,stride=stride,padding=1, bias=False),
        nn.BatchNorm2d(places),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
    )
 
class Bottleneck(nn.Module):
    def __init__(self,in_places,places, stride=1,downsampling=False, expansion = 4):
        super(Bottleneck,self).__init__()
        self.expansion = expansion
        self.downsampling = downsampling
 
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels=in_places,out_channels=places,kernel_size=1,stride=1, bias=False),
            nn.BatchNorm2d(places),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=places, out_channels=places, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(places),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=places, out_channels=places*self.expansion, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(places*self.expansion),
        )
 
        if self.downsampling:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels=in_places, out_channels=places*self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(places*self.expansion)
            )
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, x):
        residual = x
        out = self.bottleneck(x)
 
        if self.downsampling:
            residual = self.downsample(x)
 
        out += residual
        out = self.relu(out)
        return out
 
class ResNet(nn.Module):
    def __init__(self,blocks, num_classes=10, expansion = 4):
        super(ResNet,self).__init__()
        self.expansion = expansion
 
        self.conv1 = Conv1(in_planes = 3, places= 64)
 
        self.layer1 = self.make_layer(in_places = 64, places= 64, block=blocks[0], stride=1)
        self.layer2 = self.make_layer(in_places = 256,places=128, block=blocks[1], stride=2)
        self.layer3 = self.make_layer(in_places=512,places=256, block=blocks[2], stride=2)
        self.layer4 = self.make_layer(in_places=1024,places=512, block=blocks[3], stride=2)
 
        self.fc = nn.Linear(2048,num_classes)
 
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
 
    def make_layer(self, in_places, places, block, stride):
        layers = []
        layers.append(Bottleneck(in_places, places,stride, downsampling =True))
        for i in range(1, block):  # except 0
            layers.append(Bottleneck(places*self.expansion, places))
 
        return nn.Sequential(*layers)
 
 
    def forward(self, x):  
        # size means input (before the action of this line); '16' means batchsize
        x = self.conv1(x)  # [16, 3, 32, 32] (the same as img)
 
        x = self.layer1(x)  # [16, 64, 32, 32]
        x = self.layer2(x)  # [16, 256, 32, 32]
        x = self.layer3(x)  # [16, 512, 16, 16]
        x = self.layer4(x)  # [16, 1024, 8, 8]
 
        x = F.avg_pool2d(x, 4)  # [16, 2048, 4, 4]
        x = x.view(x.size(0), -1)  # [16, 2048, 1, 1]
        x = self.fc(x)  # [16, 2048]  fc: 2048 -> 10
        return x  # [16, 10]
    

def RN152(): return ResNet([3, 8, 36, 3])  # 87.64%  7.5 GFLOPs  # full model, benchmark

def test_all(net):
    with torch.no_grad():
        # for tres in [600]:
        correct = 0
        total = 0
        for data in testloader:
            img, labels = data
            img, labels = img.to(device), labels.to(device)
            out = net(img)  # out: [16, 10]
            _,pred = torch.max(out.data, 1)  # pred: [10]
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    return (100.0 * correct / total)

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
 
def load_model(net):
    net_name = "toto"  # net.__name__
    # print("Begin to load model: ", net_name)
    model = net.to(device)  # net().to(device)
    btime = time.time()
    model_dict = model.state_dict()
    model_dict = {k: model0_dict[k] for k in model_dict}  # transfer value
    model.load_state_dict(model_dict)
    etime = time.time()
    # print("Models preparation finished! Cost %.3f s " % (etime - btime))
    return model, net_name
 
modelPath = '/root/zhy2024/cifar10/models/resnet/model3.pkl'
# model0: training batchsize = 64, epoch = 20; test: 66.99%
# model1: training batchsize = 64, epoch = 50; test: 81.49%
# model2: training batchsize = 64, epoch = 100; test: 86.13%
# model3: training batchsize = 64, epoch = 120; test: 87.64%
batchSize = 64
device = torch.device("cuda:0")  # if torch.cuda.is_available() else "cpu")
testset = torchvision.datasets.CIFAR10(root='/root/zhy2024/cifar10/Cifar-10', train=False, download=False, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=batchSize, shuffle=False)
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
 
 
if __name__ == '__main__':
    net = torch.load(modelPath)
    # summary(model)
    print(test_all(net))

'''
        t2 = test_all(model)
        t3 = test_all(model)
        t4 = test_all(model)
        print(t1, t2, t3, t4)
        print("Testing latency on 80 imags: %.3f s" % (t1/4 + t2/4 + t3/4 + t4/4))'''
'''
    print("The 1st Layer: ")
    for i1 in range(1,4):
        print("the num of 1st Layer: ", i1)
        model, net_name = load_model(ResNet([i1, 8, 36, 3]))
        test_all(model)
    print("\nThe 2nd Layer: ")
    for i2 in range(1,9):
        print("the num of 2nd Layer: ", i2)
        model, net_name = load_model(ResNet([3, i2, 36, 3]))
        test_all(model)
    print("\nThe 3rd Layer: ")
    for i3 in range(1,37):
        print("the num of 3rd Layer: ", i3)
        model, net_name = load_model(ResNet([3, 8, i3, 3]))
        test_all(model)
    print("\nThe 4th Layer: ")
    for i4 in range(1,4):
        print("the num of 4th Layer: ", i4)
        model, net_name = load_model(ResNet([3, 8, 36, i4]))
        test_all(model)
    print("\nProportion Test: ")
    for j in range(1,20):
        print("the num of proportion exps: ", j)
        a,b,c,d = math.ceil(3*(20-j)/20), math.ceil(8*(20-j)/20), math.ceil(36*(20-j)/20), math.ceil(3*(20-j)/20)
        print("the num of each Layer: ", a,b,c,d)
        model, net_name = load_model(ResNet([a,b,c,d]))
        test_all(model) '''