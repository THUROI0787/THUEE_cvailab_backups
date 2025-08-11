import os
import numpy as np
from PIL import Image
from torchvision.datasets import CIFAR10

# 定义类别名称
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

# 加载CIFAR-10测试集
val_dataset = CIFAR10(root='/home/zhaory/s4/data/cifar10',
                      train=False, download=True)

# 创建保存图片的目录
os.makedirs('cifar10_test_images', exist_ok=True)

# 初始化每个类别的计数器
counters = {i: 1 for i in range(10)}  # 每个类别从1开始计数

# 遍历数据集并保存图片
for i in range(len(val_dataset)):
    image, label = val_dataset[i]
    
    # 获取类别名称和当前计数
    class_name = class_names[label]
    count = counters[label]
    
    # 构建文件名
    filename = f"{class_name}_{count}.jpg"
    filepath = os.path.join('cifar10_test_images', filename)
    
    # 保存图片
    image.save(filepath)
    
    # 更新计数器
    counters[label] += 1

print(f"所有测试图片已保存到 cifar10_test_images 目录中")