import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from sklearn.decomposition import PCA # Make sure scikit-learn is installed

# These would typically be defined globally or passed as arguments:
# VISUALIZATION_DIR = "resnet_visualizations_pca"
# CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
# CIFAR10_STD = (0.2023, 0.1994, 0.2010)

        
# --- ResNet 模型定义 ---
def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        
        # 初始卷积层
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        
        # ResNet 的主要层
        self.layer1 = self._make_layer(block, 128, layers[0])
        self.layer2 = self._make_layer(block, 256, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 512, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        
        # 全局平均池化和全连接层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers_list = [] # 使用不同的变量名以避免与外部的 layers 冲突
        layers_list.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers_list.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers_list)

    def forward(self, x, return_activations=False):
        """
        前向传播函数。
        如果 return_activations 为 True，则同时返回中间激活图。
        """
        activations = {}

        # 阶段 1: 初始卷积后
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        if return_activations:
            activations['stage1_after_conv1_relu'] = out.clone().detach()

        # 阶段 2: Layer 1 后
        out = self.layer1(out)
        if return_activations:
            activations['stage2_after_layer1'] = out.clone().detach()

        # 阶段 3: Layer 2 后
        out = self.layer2(out)
        if return_activations:
            activations['stage3_after_layer2'] = out.clone().detach()
        
        # 阶段 4: Layer 3 后 (全局平均池化前)
        out = self.layer3(out)
        if return_activations:
            activations['stage4_after_layer3'] = out.clone().detach()

        # 分类头
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        final_output = self.fc(out)
        
        if return_activations:
            return final_output, activations
        else:
            return final_output

def resnet18_custom(num_classes=10, **kwargs): # 重命名以避免与可能的 torchvision.models.resnet18 混淆
    """构造一个自定义的 ResNet-18 模型变体。"""
    return ResNet(BasicBlock, [3, 3, 2], num_classes=num_classes, **kwargs) # 使用您代码中的层配置

# --- 全局设置 ---
# 模型类别标签（CIFAR-10）
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# 图像预处理
# CIFAR-10 的均值和标准差
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
])

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用的设备: {DEVICE}")

# 固定图片路径和模型路径
IMAGE_PATH = "/home/zhaory/Wan/demo/airplane3.jpg" # 请确保此路径对您的服务器有效
MODEL_PATH = "/home/zhaory/Wan/demo/demo.pth" # 请确保此路径对您的服务器有效
VISUALIZATION_DIR = "resnet_vis_pca" # 保存可视化图片的文件夹

# --- 辅助函数：可视化激活图 ---
# def visualize_and_save_activation(tensor, filename, unnormalize_input=False):
#     """
#     可视化并保存单个激活图或预处理后的输入图像。
#     tensor: 形状为 (C, H, W) 或 (H, W) 的 PyTorch 张量。
#     filename: 保存图像的文件名。
#     unnormalize_input: 如果是预处理后的输入图像，是否需要反归一化。
#     """
#     if not os.path.exists(VISUALIZATION_DIR):
#         os.makedirs(VISUALIZATION_DIR)

#     # 从计算图中分离，移至CPU，转为NumPy数组
#     img_array = tensor.cpu().numpy()

#     if unnormalize_input: # 处理预处理后的输入图像
#         # (C, H, W) -> (H, W, C)
#         img_array = np.transpose(img_array, (1, 2, 0))
#         # 反归一化
#         mean = np.array(CIFAR10_MEAN)
#         std = np.array(CIFAR10_STD)
#         img_array = std * img_array + mean
#         img_array = np.clip(img_array, 0, 1) # 裁剪到 [0, 1] 范围
#         img_array = (img_array * 255).astype(np.uint8)
#         pil_img = Image.fromarray(img_array)
#     else: # 处理网络中间的激活图
#         if img_array.ndim == 3: # 如果是 (C, H, W)
#             # 通过在通道维度上取平均值来降维
#             # img_array = np.mean(img_array, axis=0) # 变为 (H, W)
#             # img_array = img_array[0,:,:] # 变为 (0, H, W)
#             img_array = np.max(img_array, axis=0)        
#         # 归一化到 [0, 1]
#         min_val, max_val = np.min(img_array), np.max(img_array)
#         if max_val - min_val > 1e-5: # 避免除以零
#             img_array = (img_array - min_val) / (max_val - min_val)
#         else:
#             img_array = np.zeros_like(img_array) # 如果所有值都相同，则为全黑
            
#         img_array = (img_array * 255).astype(np.uint8)
#         pil_img = Image.fromarray(img_array, mode='L') # 'L' 表示灰度图

#     pil_img.save(os.path.join(VISUALIZATION_DIR, filename))
#     print(f"已保存激活图: {os.path.join(VISUALIZATION_DIR, filename)}")


def visualize_and_save_activation(tensor, filename, unnormalize_input=False):
    """
    Visualizes and saves a single activation map or preprocessed input image.
    Uses PCA for multi-channel activation map dimensionality reduction.

    Args:
        tensor (torch.Tensor): Input tensor, shape (C, H, W) or (H, W).
        filename (str): Filename to save the image.
        unnormalize_input (bool): True if the tensor is a preprocessed input
                                   image that needs un-normalization.
    """
    # For the function to be self-contained for this snippet,
    # let's assume these are accessible. In a full script, define them globally or pass them.
    # Ensure these are defined in your main script:
    # VISUALIZATION_DIR, CIFAR10_MEAN, CIFAR10_STD

    if not os.path.exists(VISUALIZATION_DIR):
        os.makedirs(VISUALIZATION_DIR)

    img_array_np = tensor.cpu().numpy() # Convert tensor to NumPy array on CPU

    pil_img = None # Initialize variable to hold the Pillow Image object

    if unnormalize_input: # Handle preprocessed input image (typically 3-channel RGB)
        # Transpose from (C, H, W) to (H, W, C) for Pillow processing
        img_to_display = np.transpose(img_array_np, (1, 2, 0))
        
        # Un-normalize the image
        mean = np.array(CIFAR10_MEAN)
        std = np.array(CIFAR10_STD)
        img_to_display = std * img_to_display + mean
        img_to_display = np.clip(img_to_display, 0, 1) # Clip values to the valid [0,1] range
        
        # Convert to 8-bit unsigned integers (0-255 range)
        img_array_uint8 = (img_to_display * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_array_uint8) # Pillow infers RGB from 3 channels
    else: # Handle intermediate activation maps
        img_processed_for_norm = None # This will hold the 2D array before final normalization

        if img_array_np.ndim == 3: # Expected shape (C, H, W) for activations
            C, H, W = img_array_np.shape
            if C > 1: # Multi-channel activation map, apply PCA
                # Reshape data for PCA: (C, H, W) -> (H*W, C)
                # Each pixel's C-dimensional channel vector is treated as a sample
                data_for_pca = img_array_np.reshape(C, -1).T 
                
                if data_for_pca.shape[0] < 1: # Ensure there are pixels to process (H*W >= 1)
                    print(f"Warning: Image {filename} has zero spatial size (H*W={data_for_pca.shape[0]}), cannot apply PCA. Using zeros.")
                    img_processed_for_norm = np.zeros((H, W))
                else:
                    try:
                        # Apply PCA to reduce to 1 principal component for grayscale visualization
                        pca = PCA(n_components=1) 
                        principal_components = pca.fit_transform(data_for_pca) # Output shape: (H*W, 1)
                        # Reshape the principal component back to a 2D image (H, W)
                        img_processed_for_norm = principal_components.reshape(H, W)
                    except Exception as e:
                        print(f"PCA failed for {filename} (original CHW: {(C,H,W)}, PCA data input shape: {data_for_pca.shape}): {e}. Falling back to channel mean.")
                        img_processed_for_norm = np.mean(img_array_np, axis=0) # Fallback strategy
            elif C == 1: # Single-channel activation map
                img_processed_for_norm = img_array_np.squeeze(0) # Remove the channel dimension, result is (H, W)
            else: # C == 0, an unlikely edge case
                print(f"Warning: Activation map {filename} has zero channels. Visualizing as zeros.")
                img_processed_for_norm = np.zeros((H, W)) # H, W were from img_array_np.shape

        elif img_array_np.ndim == 2: # Already a 2D array (e.g., if input tensor was already H,W)
            img_processed_for_norm = img_array_np
        else:
            print(f"Warning: Activation map {filename} has unexpected dimensions: {img_array_np.ndim}. Skipping visualization.")
            return # Exit function if shape is not processable

        # Normalize the processed 2D array (img_processed_for_norm) to [0, 1] range
        if img_processed_for_norm is not None:
            min_val = np.min(img_processed_for_norm)
            max_val = np.max(img_processed_for_norm)
            
            if (max_val - min_val) > 1e-6: # Check for a non-zero range to avoid division by zero
                img_normalized = (img_processed_for_norm - min_val) / (max_val - min_val)
            else: # If the range is zero (e.g., all values in the processed map are the same)
                img_normalized = np.zeros_like(img_processed_for_norm) # Create a black image
            
            # Convert to 8-bit unsigned integers (0-255 range) for image saving
            img_array_uint8 = (img_normalized * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_array_uint8, mode='L') # 'L' mode for grayscale

    # Save the resulting image if it was created
    if pil_img:
        try:
            save_path = os.path.join(VISUALIZATION_DIR, filename)
            pil_img.save(save_path)
            print(f"Saved activation: {save_path}")
        except Exception as e:
            print(f"Failed to save image {filename}: {e}")
    else:
        print(f"Skipped saving {filename} as no image was processed (e.g., due to unexpected input dimensions).")
        
        
# --- 主执行逻辑 ---
def main():
    # 1. 加载模型
    model = resnet18_custom(num_classes=10)
    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict, strict=False) # strict=False 以处理可能的键不匹配
    except FileNotFoundError:
        print(f"错误: 模型文件未找到于 {MODEL_PATH}")
        return
    except Exception as e:
        print(f"加载模型权重时出错: {e}")
        return
        
    model.to(DEVICE)
    model.eval() # 设置为评估模式

    # 2. 加载并预处理图像
    if not os.path.exists(IMAGE_PATH):
        print(f"错误: 输入图片未找到于 {IMAGE_PATH}")
        return
        
    try:
        image = Image.open(IMAGE_PATH).convert("RGB")
    except Exception as e:
        print(f"打开图片时出错 {IMAGE_PATH}: {e}")
        return

    input_tensor_transformed = TRANSFORM(image) # (C, H, W)
    input_batch = input_tensor_transformed.unsqueeze(0).to(DEVICE) # (1, C, H, W)

    # 3. 模型推理并获取激活图
    with torch.no_grad():
        output, intermediate_activations = model(input_batch, return_activations=True)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_idx = probabilities.argmax().item()
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = probabilities[predicted_idx].item()

    print(f"\n模型预测结果:")
    print(f"  输入图片: {IMAGE_PATH}")
    print(f"  预测类别: {predicted_class} (索引: {predicted_idx})")
    print(f"  置信度: {confidence:.4f}")

    # 4. 可视化并保存激活图
    print("\n正在保存激活图...")
    
    # 可视化预处理后的输入图像 (第0阶段)
    visualize_and_save_activation(
        input_tensor_transformed, 
        "airplane3_00_preprocessed_input.png", 
        unnormalize_input=True
    )

    # 可视化网络中间的激活图
    stage_counter = 1
    for stage_name, activation_tensor_batch in intermediate_activations.items():
        # 激活图张量的形状通常是 [batch_size, channels, height, width]
        # 我们只取 batch 中的第一个样本进行可视化
        activation_tensor_single = activation_tensor_batch[0] # (C, H, W)
        
        filename = f"airplane3_{stage_counter:02d}_{stage_name}.png"
        visualize_and_save_activation(activation_tensor_single, filename)
        stage_counter += 1
        
    print("\n所有激活图已保存至文件夹:", VISUALIZATION_DIR)

if __name__ == "__main__":
    main()
