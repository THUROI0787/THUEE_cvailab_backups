import torch
import torch.nn as nn
import torch.nn.functional as F

# class BinActive(torch.autograd.Function):
#     '''
#     Binarize the input activations.
#     The mean across channel dimension is returned as a detached value
#     and its gradient is not propagated by this function.
#     '''
#     @staticmethod
#     def forward(ctx, input_tensor):
#         # Save input_tensor for backward pass if it's needed for gradient calculation
#         # based on its original values (e.g. for STE)
#         ctx.save_for_backward(input_tensor)  # 全精度用于反向传播
        
#         # Calculate mean of absolute values across channel dimension (dim 1 for NCHW)
#         # This mean is often used in some BNN variants but might not directly participate in gradient for 'output_binarized'
#         mean_abs = torch.mean(input_tensor.abs(), 1, keepdim=True)
        
#         # Binarize the input tensor to -1 or 1
#         output_binarized = input_tensor.sign()
        
#         # In some BNNs, sign(0) might be an issue. Common practice is to map 0 to +1 or -1.
#         # torch.sign(0) is 0. If specific handling for 0 is needed, it can be added here.
#         # E.g., output_binarized[output_binarized == 0] = 1.0
        
#         # Forward returns the binarized activations and the mean (detached in terms of grad path through BinActive)
#         return output_binarized, mean_abs

#     @staticmethod
#     def backward(ctx, grad_output_binarized, grad_output_mean_abs):
#         # grad_output_mean_abs is the gradient for the second output of forward (mean_abs).
#         # If mean_abs is not supposed to contribute to the gradient of the input_tensor
#         # or is detached, then grad_output_mean_abs might be None or ignored.
#         # The original backward only used the gradient of the first output.

#         input_tensor, = ctx.saved_tensors # Retrieve saved input
        
#         # Straight-Through Estimator (STE) for the sign function:
#         # Pass gradient through for inputs in [-1, 1], zero out otherwise.
#         # This is a common STE variant.
#         grad_input = grad_output_binarized.clone()
#         grad_input[input_tensor.ge(1)] = 0  # Zero gradient if input was >= 1
#         grad_input[input_tensor.le(-1)] = 0 # Zero gradient if input was <= -1
        
#         # The backward function must return a gradient for each input to forward.
#         # forward had one input: input_tensor. So we return one gradient: grad_input.
#         return grad_input

# class BinConv2d(nn.Module):
#     def __init__(self, input_channels, output_channels,
#             kernel_size=-1, stride=-1, padding=-1, dropout=0):
#         super(BinConv2d, self).__init__()
#         self.layer_type = 'BinConv2d'
#         # kernel_size, stride, padding are used by self.conv
#         # self.kernel_size = kernel_size 
#         # self.stride = stride
#         # self.padding = padding
#         self.dropout_ratio = dropout

#         self.bn = nn.BatchNorm2d(input_channels, eps=1e-4, momentum=0.1, affine=True)
#         # It's unusual to initialize BN weights to 1.0 directly like this if affine=True,
#         # as they are learnable. Default init is usually fine.
#         # self.bn.weight.data.fill_(1.0) # More explicit way to fill with 1.0
#         # self.bn.bias.data.fill_(0.0)   # And biases to 0.0
#         # The original code: self.bn.weight.data = self.bn.weight.data.zero_().add(1.0)
#         # This is equivalent to self.bn.weight.data.fill_(1.0) if weight was zeroed first.
#         # Let's stick to a more standard way or keep original if it's crucial for the paper.
#         # For now, keeping the original re-initialization logic:
#         if self.bn.weight is not None: # Check if affine is True
#              self.bn.weight.data.zero_().add_(1.0) # Original way
#         if self.bn.bias is not None: # BN bias is also typically initialized to 0
#             self.bn.bias.data.zero_()


#         if dropout!=0:
#             self.dropout = nn.Dropout(dropout)
#         self.conv = nn.Conv2d(input_channels, output_channels,
#                 kernel_size=kernel_size, stride=stride, padding=padding)
#         self.relu = nn.ReLU(inplace=True)
    
#     def forward(self, x):
#         x = self.bn(x)
#         # BinActive.apply(x) is the way to call the new-style autograd.Function
#         x_binarized, _ = BinActive.apply(x) # We get two outputs, ignore mean_abs for main path
#                                           # if its gradient isn't used by BinActive's backward
        
#         if self.dropout_ratio!=0:
#             x_binarized = self.dropout(x_binarized) # Apply dropout to binarized activations
        
#         x = self.conv(x_binarized) # Use binarized activations as input to convolution
#         x = self.relu(x)
#         return x

# new
class BinActive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor):
        ctx.save_for_backward(input_tensor)
        output_binarized = input_tensor.sign()
        return output_binarized

    @staticmethod
    def backward(ctx, grad_output_binarized):
        input_tensor, = ctx.saved_tensors
        grad_input = grad_output_binarized.clone()
        grad_input[input_tensor.ge(1)] = 0
        grad_input[input_tensor.le(-1)] = 0
        return grad_input

class BinConv2d(nn.Module):
    def __init__(self, input_channels, output_channels,
                 kernel_size, stride=1, padding=0, dropout=0, has_bn=True):
        super(BinConv2d, self).__init__()
        self.has_bn = has_bn
        self.dropout_ratio = dropout

        if self.has_bn:
            self.bn = nn.BatchNorm2d(input_channels, eps=1e-4, momentum=0.1, affine=True)
        
        if dropout > 0:
            self.dropout = nn.Dropout(dropout)
            
        self.conv = nn.Conv2d(input_channels, output_channels,
                              kernel_size=kernel_size, stride=stride, padding=padding)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        if self.has_bn:
            x = self.bn(x)
        
        # Binarize activations
        x = BinActive.apply(x)
        
        if self.dropout_ratio > 0:
            x = self.dropout(x)
        
        x = self.conv(x)
        x = self.relu(x)
        return x


class Net_00(nn.Module):
    def __init__(self):
        super(Net_00, self).__init__()
        super(Net_00, self).__init__()
        # The network architecture (NIN - Network In Network) with binarized convolutional layers
        self.xnor_00 = nn.Sequential(
                # First layer is often kept full-precision
                nn.Conv2d(3, 192, kernel_size=5, stride=1, padding=2),  # 0
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params
                nn.ReLU(inplace=True),  # 2
                # BinConv2d(3, 192, kernel_size=5, stride=1, padding=2),
                
                BinConv2d(192, 160, kernel_size=1, stride=1, padding=0),  # 3
                BinConv2d(160,  96, kernel_size=1, stride=1, padding=0),  # 4
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # 5

                BinConv2d( 96, 192, kernel_size=5, stride=1, padding=2, dropout=0.5),  # 6
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),  # 7
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),  # 8
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1),  # 9

                BinConv2d(192, 192, kernel_size=3, stride=1, padding=1, dropout=0.5),  # 10
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                
                # Last classification layer is often kept full-precision
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params  # 12
                nn.Conv2d(192,  10, kernel_size=1, stride=1, padding=0),  # 13
                nn.ReLU(inplace=True),
                # BinConv2d(192, 10, kernel_size=1, stride=1, padding=0, dropout=0),
                nn.AvgPool2d(kernel_size=8, stride=1, padding=0), # Global Average Pooling like
                )
        
    def forward(self, x):
        # This clamping of BatchNorm weights in every forward pass is unusual.
        # It might be a specific technique for this BNN model.
        # If affine=False for some BN layers, m.weight might be None.
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None: # Check existence and not None
                    m.weight.data.clamp_(min=0.01)
                # Biases of BN are usually learnable too if affine=True
                # if hasattr(m, 'bias') and m.bias is not None:
                #     pass # No clamping specified for bias in original
        x = self.xnor_00(x)
        x = x.view(x.size(0), 10) # Flatten for classification
        return x

class Net_01(nn.Module):
    def __init__(self):
        super(Net_01, self).__init__()
        super(Net_01, self).__init__()
        # The network architecture (NIN - Network In Network) with binarized convolutional layers

        self.xnor_01 = nn.Sequential(
                # First layer is often kept full-precision
                nn.Conv2d(3, 192, kernel_size=5, stride=1, padding=2),  # 0
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # 1
                nn.ReLU(inplace=True), # 2
                # BinConv2d(3, 192, kernel_size=5, stride=1, padding=2),
                
                BinConv2d(192, 160, kernel_size=1, stride=1, padding=0), # 3
                BinConv2d(160,  96, kernel_size=1, stride=1, padding=0),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

                BinConv2d( 96, 192, kernel_size=5, stride=1, padding=2, dropout=0.5), # 6
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1), # 9

                BinConv2d(192, 192, kernel_size=3, stride=1, padding=1, dropout=0.5), # 10
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                
                # Last classification layer is often kept full-precision
                # nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params
                # nn.Conv2d(192,  10, kernel_size=1, stride=1, padding=0),
                # nn.ReLU(inplace=True),
                BinConv2d(192, 10, kernel_size=1, stride=1, padding=0, dropout=0), # 12
                nn.AvgPool2d(kernel_size=8, stride=1, padding=0), # Global Average Pooling like
                )
        
    def forward(self, x):
        # This clamping of BatchNorm weights in every forward pass is unusual.
        # It might be a specific technique for this BNN model.
        # If affine=False for some BN layers, m.weight might be None.
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None: # Check existence and not None
                    m.weight.data.clamp_(min=0.01)
                # Biases of BN are usually learnable too if affine=True
                # if hasattr(m, 'bias') and m.bias is not None:
                #     pass # No clamping specified for bias in original
        x = self.xnor_01(x)
        x = x.view(x.size(0), 10) # Flatten for classification
        return x

class Net_11(nn.Module):
    def __init__(self):
        super(Net_11, self).__init__()
        super(Net_11, self).__init__()
        # The network architecture (NIN - Network In Network) with binarized convolutional layers
             
        self.xnor_11 = nn.Sequential(
                # First layer is often kept full-precision
                # nn.Conv2d(3, 192, kernel_size=5, stride=1, padding=2),
                # nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params
                # nn.ReLU(inplace=True),
                BinConv2d(3, 192, kernel_size=5, stride=1, padding=2),
                
                BinConv2d(192, 160, kernel_size=1, stride=1, padding=0),
                BinConv2d(160,  96, kernel_size=1, stride=1, padding=0),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

                BinConv2d( 96, 192, kernel_size=5, stride=1, padding=2, dropout=0.5),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1),

                BinConv2d(192, 192, kernel_size=3, stride=1, padding=1, dropout=0.5),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                
                # Last classification layer is often kept full-precision
                # nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params
                # nn.Conv2d(192,  10, kernel_size=1, stride=1, padding=0),
                # nn.ReLU(inplace=True),
                BinConv2d(192, 10, kernel_size=1, stride=1, padding=0, dropout=0),
                nn.AvgPool2d(kernel_size=8, stride=1, padding=0), # Global Average Pooling like
                )

    def forward(self, x):
        # This clamping of BatchNorm weights in every forward pass is unusual.
        # It might be a specific technique for this BNN model.
        # If affine=False for some BN layers, m.weight might be None.
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None: # Check existence and not None
                    m.weight.data.clamp_(min=0.01)
                # Biases of BN are usually learnable too if affine=True
                # if hasattr(m, 'bias') and m.bias is not None:
                #     pass # No clamping specified for bias in original
        x = self.xnor_11(x)
        x = x.view(x.size(0), 10) # Flatten for classification
        return x
    
class Net_small(nn.Module):
    """
    An optimized, smaller binary network structure for CIFAR-10.
    It follows a more traditional VGG-style of progressively increasing
    channels while decreasing spatial resolution.
    """
    def __init__(self, num_classes=10):
        super(Net_small, self).__init__()
        
        self.features = nn.Sequential(
            # === Initial Full-Precision Layer ===
            # This is a critical layer. We reduce channels from 192 to 128
            # and kernel size from 5x5 to 3x3 for significant parameter saving.
            nn.Conv2d(3, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128, eps=1e-4, momentum=0.1, affine=True),
            nn.ReLU(inplace=True),

            # === Block 1 ===
            BinConv2d(128, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2), # 32x32 -> 16x16

            # === Block 2 ===
            BinConv2d(128, 256, kernel_size=3, padding=1),
            BinConv2d(256, 256, kernel_size=3, padding=1, dropout=0.5),
            nn.MaxPool2d(kernel_size=2, stride=2), # 16x16 -> 8x8

            # === Block 3 ===
            BinConv2d(256, 512, kernel_size=3, padding=1),
            BinConv2d(512, 512, kernel_size=3, padding=1, dropout=0.5),
            
            # === Classifier Layer ===
            # The final binarized layer that acts as the classifier head
            # before global average pooling. No Batch Norm here is a common choice.
            BinConv2d(512, num_classes, kernel_size=1, padding=0, has_bn=False),
            
            # Global Average Pooling to flatten the 8x8 feature map
            nn.AvgPool2d(kernel_size=8)
        )

    def forward(self, x):
        # The clamping from the original network can be kept if it's a key
        # part of the training strategy.
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    m.weight.data.clamp_(min=0.01)

        x = self.features(x)
        # Reshape the output to (batch_size, num_classes)
        x = x.view(x.size(0), -1)
        return x

class Net_small2(nn.Module):
    """
    一個為 CIFAR-10 設計的、極致輕量級的二值化網路。
    此架構在深度和寬度上都進行了大幅裁減。
    """
    def __init__(self, num_classes=10):
        super(Net_small2, self).__init__()
        
        self.features = nn.Sequential(
            # === 初始全精度層 ===
            # 將初始通道數降至64，極大地減少了第一層的參數量
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64, eps=1e-4, momentum=0.1, affine=True),
            nn.ReLU(inplace=True),

            # === 特徵提取區塊 1 ===
            BinConv2d(64, 64, kernel_size=3, padding=1, dropout=0.2), # 加入輕微的dropout
            nn.MaxPool2d(kernel_size=2, stride=2), # 32x32 -> 16x16

            # === 特徵提取區塊 2 ===
            BinConv2d(64, 128, kernel_size=3, padding=1),
            BinConv2d(128, 128, kernel_size=3, padding=1, dropout=0.5),
            nn.MaxPool2d(kernel_size=2, stride=2), # 16x16 -> 8x8
            
            # === 分類器層 ===
            # 直接從 128 通道連接到分類器
            BinConv2d(128, num_classes, kernel_size=1, padding=0),
            
            # 全局平均池化
            nn.AvgPool2d(kernel_size=8)
        )

    def forward(self, x):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) and m.affine:
                m.weight.data.clamp_(min=0.01)

        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x
    
class Net_mid(nn.Module):
    """
    一個為 CIFAR-10 設計的、參數緊湊的二值化網路 (約 0.33M 參數)。
    此架構在參數量和模型性能之間取得了很好的平衡，明確小於原始的 Net_01。
    """
    def __init__(self, num_classes=10):
        super(Net_mid, self).__init__()
        
        self.features = nn.Sequential(
            # === 初始全精度層 ===
            nn.Conv2d(3, 96, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(96, eps=1e-4, momentum=0.1, affine=True),
            nn.ReLU(inplace=True),

            # === 特徵提取區塊 1 ===
            BinConv2d(96, 96, kernel_size=3, padding=1, dropout=0.2),
            nn.MaxPool2d(kernel_size=2, stride=2), # 32x32 -> 16x16

            # === 特徵提取區塊 2 ===
            # 使用一個 3x3 卷積擴展特徵，然後用一個 1x1 卷積進行通道整合，非常高效
            BinConv2d(96, 192, kernel_size=3, padding=1),
            BinConv2d(192, 192, kernel_size=1, padding=0), # 高效的 1x1 卷積
            nn.MaxPool2d(kernel_size=2, stride=2), # 16x16 -> 8x8

            # === 特徵提取區塊 3 ===
            # 同樣使用 3x3 和 1x1 的組合，並加入 Dropout
            BinConv2d(192, 192, kernel_size=3, padding=1, dropout=0.5),
            BinConv2d(192, 192, kernel_size=1, padding=0),
            
            # === 分類器層 ===
            BinConv2d(192, num_classes, kernel_size=1, padding=0),
            
            # 全局平均池化
            nn.AvgPool2d(kernel_size=8)
        )

    def forward(self, x):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) and m.affine:
                m.weight.data.clamp_(min=0.01)

        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x