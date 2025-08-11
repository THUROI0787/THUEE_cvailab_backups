import torch
import torch.nn as nn
import torch.nn.functional as F

class BinActive(torch.autograd.Function):
    '''
    Binarize the input activations.
    The mean across channel dimension is returned as a detached value
    and its gradient is not propagated by this function.
    '''
    @staticmethod
    def forward(ctx, input_tensor):
        # Save input_tensor for backward pass if it's needed for gradient calculation
        # based on its original values (e.g. for STE)
        ctx.save_for_backward(input_tensor) # Full precision for backward propagation
        
        # Calculate mean of absolute values across channel dimension (dim 1 for NCHW)
        # This mean is often used in some BNN variants but might not directly participate in gradient for 'output_binarized'
        # mean_abs = torch.mean(input_tensor.abs(), 1, keepdim=True) # Original code had this, but it's not used if only one value is returned by forward for grad purposes
        
        # Binarize the input tensor to -1 or 1
        output_binarized = input_tensor.sign()
        
        # Handle sign(0) if necessary. torch.sign(0) is 0.
        # For BNNs, it's common to map 0 to +1 or -1.
        # Example: output_binarized[output_binarized == 0] = 1.0
        
        # The original forward returned two values. If only the binarized output is used
        # and its gradient is relevant for the input_tensor, returning only one value
        # simplifies the backward signature. Assuming the mean_abs was for other purposes
        # or its gradient path was detached.
        # For clarity matching the original backward, let's assume mean_abs was indeed an output.
        mean_abs = torch.mean(input_tensor.abs(), 1, keepdim=True) # Keeping it as per original provided code structure
        return output_binarized, mean_abs

    @staticmethod
    def backward(ctx, grad_output_binarized, grad_output_mean_abs):
        # grad_output_mean_abs is the gradient for the second output of forward (mean_abs).
        # If mean_abs is not supposed to contribute to the gradient of the input_tensor
        # or is detached, then grad_output_mean_abs might be None or ignored.
        # The original backward only used the gradient of the first output.

        input_tensor, = ctx.saved_tensors # Retrieve saved input
        
        # Straight-Through Estimator (STE) for the sign function:
        # Pass gradient through for inputs in [-1, 1], zero out otherwise.
        # This is a common STE variant (clip rule).
        grad_input = grad_output_binarized.clone()
        grad_input[input_tensor.ge(1)] = 0  # Zero gradient if input was >= 1
        grad_input[input_tensor.le(-1)] = 0 # Zero gradient if input was <= -1
        
        # The backward function must return a gradient for each input to forward.
        # forward had one input: input_tensor. So we return one gradient: grad_input.
        return grad_input

class BinConv2d(nn.Module):
    def __init__(self, input_channels, output_channels,
            kernel_size=-1, stride=-1, padding=-1, dropout=0, first_layer=False): # Added first_layer flag
        super(BinConv2d, self).__init__()
        self.layer_type = 'BinConv2d'
        self.dropout_ratio = dropout
        self.first_layer = first_layer # To skip BinActive if it's the very first conv layer

        # For non-first layers, apply BN and BinActive
        if not self.first_layer:
            self.bn = nn.BatchNorm2d(input_channels, eps=1e-4, momentum=0.1, affine=True)
            if self.bn.weight is not None: # Check if affine is True
                 self.bn.weight.data.fill_(1.0) # Initialize weights to 1
            if self.bn.bias is not None: # BN bias is also typically initialized to 0
                self.bn.bias.data.zero_()
        
        if dropout!=0:
            self.dropout = nn.Dropout(dropout)
            
        self.conv = nn.Conv2d(input_channels, output_channels,
                kernel_size=kernel_size, stride=stride, padding=padding)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        if not self.first_layer:
            x = self.bn(x)
            # BinActive.apply(x) is the way to call the new-style autograd.Function
            # The original BinActive returned two values, but only the first was used in BinConv2d's forward
            x_binarized, _ = BinActive.apply(x) # Ignore mean_abs for the main path
        else:
            # For the first layer, we don't apply BinActive (activations are from input image)
            # Weights of the first layer might still be binarized during training,
            # but that's handled by how the nn.Conv2d weights are binarized, not by BinActive on inputs.
            # Here, BinConv2d is primarily about binarizing *activations* before conv.
            # If the first layer's weights are full precision, and activations are original image, then this is fine.
            # If first layer's weights ARE binarized, its input activations (raw image data) aren't typically binarized by BinActive.
            x_binarized = x # Pass through for the first layer

        if self.dropout_ratio!=0:
            x_binarized = self.dropout(x_binarized) # Apply dropout to binarized (or original if first_layer) activations
        
        x = self.conv(x_binarized) # Use binarized activations as input to convolution
        x = self.relu(x)
        return x

class Net_00(nn.Module): # First and Last layers are Full-Precision
    def __init__(self, num_classes=10, input_channels=1): # MNIST: 1 input channel
        super(Net_00, self).__init__()
        self.xnor_00 = nn.Sequential(
                # First layer is full-precision for MNIST (1 channel)
                nn.Conv2d(input_channels, 192, kernel_size=5, stride=1, padding=2),
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True),
                nn.ReLU(inplace=True),
                
                BinConv2d(192, 160, kernel_size=1, stride=1, padding=0),
                BinConv2d(160,  96, kernel_size=1, stride=1, padding=0),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1), # 28x28 -> 14x14

                BinConv2d( 96, 192, kernel_size=5, stride=1, padding=2, dropout=0.4),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1),  # 14x14 -> 7x7

                BinConv2d(192, 192, kernel_size=3, stride=1, padding=1, dropout=0.4),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                
                # Last classification layer is full-precision
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True),
                nn.Conv2d(192,  num_classes, kernel_size=1, stride=1, padding=0),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(kernel_size=7, stride=1, padding=0), # Global Average Pooling for 7x7 feature map
                )
        
    def forward(self, x):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None:
                    m.weight.data.clamp_(min=0.01)
        x = self.xnor_00(x)
        x = x.view(x.size(0), -1) # Flatten for classification (original had 10, making it flexible)
        return x

class Net_01(nn.Module): # First layer Full-Precision, Last layer Binarized
    def __init__(self, num_classes=10, input_channels=1): # MNIST: 1 input channel
        super(Net_01, self).__init__()
        self.xnor_01 = nn.Sequential(
                # First layer is full-precision for MNIST (1 channel)
                nn.Conv2d(input_channels, 192, kernel_size=5, stride=1, padding=2),
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True),
                nn.ReLU(inplace=True),
                
                BinConv2d(192, 160, kernel_size=1, stride=1, padding=0),
                BinConv2d(160,  96, kernel_size=1, stride=1, padding=0),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1), # 28x28 -> 14x14

                BinConv2d( 96, 192, kernel_size=5, stride=1, padding=2, dropout=0.4),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1),  # 14x14 -> 7x7

                BinConv2d(192, 192, kernel_size=3, stride=1, padding=1, dropout=0.4),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                
                # Last classification layer is binarized
                BinConv2d(192, num_classes, kernel_size=1, stride=1, padding=0, dropout=0),
                # Note: The ReLU from BinConv2d is kept. Some BNNs might omit ReLU for the final layer before GAP.
                nn.AvgPool2d(kernel_size=7, stride=1, padding=0), # Global Average Pooling for 7x7 feature map
                )
        
    def forward(self, x):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None:
                    m.weight.data.clamp_(min=0.01)
        x = self.xnor_01(x)
        x = x.view(x.size(0), -1) # Flatten
        return x

class Net_11(nn.Module): # First and Last layers are Binarized
    def __init__(self, num_classes=10, input_channels=1): # MNIST: 1 input channel
        super(Net_11, self).__init__()
        # The first BinConv2d will handle input_channels.
        # For a binarized first layer, the input to its conv operation (after potential BN and BinActive)
        # needs careful consideration. Typically, the raw input image is not passed through BinActive.
        # The `first_layer=True` flag in my modified BinConv2d handles this: it skips BN and BinActive.
        # So, for Net_11, the first nn.Conv2d's weights would be binarized, and it acts on raw (normalized) image data.

        self.xnor_11 = nn.Sequential(
                # First layer is binarized. Using BinConv2d but ensuring BinActive is skipped for raw input.
                # The original BinConv2d always applied BN then BinActive. This might not be intended for the *very first* layer.
                # Let's assume the original intent for "BinConv2d(3, 192,...)" for CIFAR10 meant the *weights* are binarized,
                # and the activations *after* this conv (and its BN/ReLU) are then inputs to the *next* BinConv2d.
                # If the first layer's *activations* (i.e. input image) are also to be binarized,
                # then BinActive would apply to the input image.
                # For now, I'll use BinConv2d with the `first_layer=True` modification, which skips BN and BinActive for the input x.
                # This means the conv weights of this layer are intended to be binarized by the training algorithm,
                # and it operates on the raw (normalized) input pixels.
                BinConv2d(input_channels, 192, kernel_size=5, stride=1, padding=2, first_layer=True), # No BN/BinActive on raw input
                # Original structure had ReLU in BinConv2d.
                
                BinConv2d(192, 160, kernel_size=1, stride=1, padding=0),
                BinConv2d(160,  96, kernel_size=1, stride=1, padding=0),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1), # 28x28 -> 14x14

                BinConv2d( 96, 192, kernel_size=5, stride=1, padding=2, dropout=0.4),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1),  # 14x14 -> 7x7

                BinConv2d(192, 192, kernel_size=3, stride=1, padding=1, dropout=0.4),
                BinConv2d(192, 192, kernel_size=1, stride=1, padding=0),
                
                # Last classification layer is binarized
                BinConv2d(192, num_classes, kernel_size=1, stride=1, padding=0, dropout=0),
                nn.AvgPool2d(kernel_size=7, stride=1, padding=0), # Global Average Pooling for 7x7
                )

    def forward(self, x):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None:
                    m.weight.data.clamp_(min=0.01)
        x = self.xnor_11(x)
        x = x.view(x.size(0), -1) # Flatten
        return x

