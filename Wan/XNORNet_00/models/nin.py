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
        ctx.save_for_backward(input_tensor)
        
        # Calculate mean of absolute values across channel dimension (dim 1 for NCHW)
        # This mean is often used in some BNN variants but might not directly participate in gradient for 'output_binarized'
        mean_abs = torch.mean(input_tensor.abs(), 1, keepdim=True)
        
        # Binarize the input tensor to -1 or 1
        output_binarized = input_tensor.sign()
        
        # In some BNNs, sign(0) might be an issue. Common practice is to map 0 to +1 or -1.
        # torch.sign(0) is 0. If specific handling for 0 is needed, it can be added here.
        # E.g., output_binarized[output_binarized == 0] = 1.0
        
        # Forward returns the binarized activations and the mean (detached in terms of grad path through BinActive)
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
        # This is a common STE variant.
        grad_input = grad_output_binarized.clone()
        grad_input[input_tensor.ge(1)] = 0  # Zero gradient if input was >= 1
        grad_input[input_tensor.le(-1)] = 0 # Zero gradient if input was <= -1
        
        # The backward function must return a gradient for each input to forward.
        # forward had one input: input_tensor. So we return one gradient: grad_input.
        return grad_input

class BinConv2d(nn.Module):
    def __init__(self, input_channels, output_channels,
            kernel_size=-1, stride=-1, padding=-1, dropout=0):
        super(BinConv2d, self).__init__()
        self.layer_type = 'BinConv2d'
        # kernel_size, stride, padding are used by self.conv
        # self.kernel_size = kernel_size 
        # self.stride = stride
        # self.padding = padding
        self.dropout_ratio = dropout

        self.bn = nn.BatchNorm2d(input_channels, eps=1e-4, momentum=0.1, affine=True)
        # It's unusual to initialize BN weights to 1.0 directly like this if affine=True,
        # as they are learnable. Default init is usually fine.
        # self.bn.weight.data.fill_(1.0) # More explicit way to fill with 1.0
        # self.bn.bias.data.fill_(0.0)   # And biases to 0.0
        # The original code: self.bn.weight.data = self.bn.weight.data.zero_().add(1.0)
        # This is equivalent to self.bn.weight.data.fill_(1.0) if weight was zeroed first.
        # Let's stick to a more standard way or keep original if it's crucial for the paper.
        # For now, keeping the original re-initialization logic:
        if self.bn.weight is not None: # Check if affine is True
             self.bn.weight.data.zero_().add_(1.0) # Original way
        if self.bn.bias is not None: # BN bias is also typically initialized to 0
            self.bn.bias.data.zero_()


        if dropout!=0:
            self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv2d(input_channels, output_channels,
                kernel_size=kernel_size, stride=stride, padding=padding)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.bn(x)
        # BinActive.apply(x) is the way to call the new-style autograd.Function
        x_binarized, _ = BinActive.apply(x) # We get two outputs, ignore mean_abs for main path
                                          # if its gradient isn't used by BinActive's backward
        
        if self.dropout_ratio!=0:
            x_binarized = self.dropout(x_binarized) # Apply dropout to binarized activations
        
        x = self.conv(x_binarized) # Use binarized activations as input to convolution
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, flag):
        super(Net, self).__init__()
        super(Net, self).__init__()
        self.flag = flag
        # The network architecture (NIN - Network In Network) with binarized convolutional layers
        self.xnor = nn.Sequential(
                # First layer is often kept full-precision
                nn.Conv2d(3, 192, kernel_size=5, stride=1, padding=2),
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params
                nn.ReLU(inplace=True),
                # BinConv2d(3, 192, kernel_size=5, stride=1, padding=2),
                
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
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params
                nn.Conv2d(192,  10, kernel_size=1, stride=1, padding=0),
                nn.ReLU(inplace=True),
                # BinConv2d(192, 10, kernel_size=1, stride=1, padding=0, dropout=0),
                nn.AvgPool2d(kernel_size=8, stride=1, padding=0), # Global Average Pooling like
                )
        
        self.xnor_0_1 = nn.Sequential(
                # First layer is often kept full-precision
                nn.Conv2d(3, 192, kernel_size=5, stride=1, padding=2),
                nn.BatchNorm2d(192, eps=1e-4, momentum=0.1, affine=True), # affine=True for learnable params
                nn.ReLU(inplace=True),
                # BinConv2d(3, 192, kernel_size=5, stride=1, padding=2),
                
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
        
        self.xnor_1_1 = nn.Sequential(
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
        if self.flag == 0:
            # print('00000000000')
            x = self.xnor(x)
        elif self.flag == 1:
            # print('1111111111')
            x = self.xnor_0_1(x)
        elif self.flag == 2:
            # print('2222222222')
            x = self.xnor_1_1(x)
        x = x.view(x.size(0), 10) # Flatten for classification
        return x
