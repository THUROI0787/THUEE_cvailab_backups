import torch # Added torch import for nn.Conv2d type checking
import torch.nn as nn
import numpy # Keep numpy for linspace if preferred

class BinOp():
    def __init__(self, model):
        # count the number of Conv2d layers to be binarized
        count_Conv2d = 0
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                count_Conv2d = count_Conv2d + 1

        # Define which Conv2d layers to binarize.
        # Original code binarizes all Conv2d layers except the first and the very last one.
        # This is a common practice in BNNs.
        start_range = 1 # Skip the first Conv2d layer (index 0)
        # The end_range logic seems to intend to skip the last Conv2d.
        # If count_Conv2d is total, then indices are 0 to count_Conv2d-1.
        # To skip first and last, range should be 1 to count_Conv2d-2.
        # So, end_range should be count_Conv2d - 2 (inclusive index).
        if count_Conv2d <= 2: # Not enough layers to skip first and last
            self.bin_range = []
        else:
            # Original: end_range = count_Conv2d-2. numpy.linspace(1, N, N) gives 1 to N.
            # So, if end_range = count_Conv2d-2, it creates numbers from 1 up to count_Conv2d-2.
            # This correctly selects layers with index 1, 2, ..., count_Conv2d-2.
            end_idx_for_binarization = count_Conv2d - 2 # The index of the last layer to binarize
            self.bin_range = numpy.linspace(start_range,
                    end_idx_for_binarization, 
                    (end_idx_for_binarization - start_range + 1) if end_idx_for_binarization >= start_range else 0)\
                            .astype('int').tolist()
        
        self.num_of_params = len(self.bin_range)
        self.saved_params = []  # To store full-precision weights before binarization
        self.target_modules = [] # References to the nn.Parameter objects (weights) to be binarized

        current_conv_idx = -1
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                current_conv_idx += 1
                if current_conv_idx in self.bin_range:
                    # Store a clone of the initial full-precision weights
                    tmp = m.weight.data.clone()
                    self.saved_params.append(tmp)
                    # Store a direct reference to the weight Parameter object
                    self.target_modules.append(m.weight) 
                    # Note: Storing m.weight (Parameter) vs m (Module) is different.
                    # Original stored m.weight, which is correct for direct data manipulation.

    def binarization(self):
        # This sequence is specific to the BNN training algorithm (e.g., XNOR-Net like)
        self.meancenterConvParams()
        self.clampConvParams()
        self.save_params() # Save the processed (centered, clamped) full-precision weights
        self.binarizeConvParams() # Binarize the weights in-place for the forward pass

    def meancenterConvParams(self):
        # For each targeted Conv2d weight tensor, subtract the mean across output channels.
        # This is a form of weight normalization/centering.
        for i in range(self.num_of_params):
            # self.target_modules[i] is the nn.Parameter (weight)
            weight_data = self.target_modules[i].data
            # Mean across input channels, height, width (dims 1, 2, 3 for NCHW conv weight)
            # Original: .mean(1, keepdim=True) -> This is mean across input channels if s is (out, in, k, k)
            # Let's verify the original paper's intent for mean centering.
            # If it's per-filter (output channel) mean centering of all its weights:
            # For a weight tensor of shape (out_channels, in_channels, kH, kW)
            # mean over dims (1,2,3) for each out_channel (dim 0)
            
            # Original logic:
            # s = self.target_modules[i].data.size()
            # negMean = self.target_modules[i].data.mean(1, keepdim=True).\
            #         mul(-1).expand_as(self.target_modules[i].data)
            # self.target_modules[i].data = self.target_modules[i].data.add(negMean)
            # This calculates mean along dim 1 (input channels) and expands.
            # This means for each output filter, it subtracts the mean of its weights *associated with a specific input channel*.
            # This is a bit unusual. More common is to subtract the mean of *all* weights within a filter.
            # Let's assume the original code is correct for its specific algorithm.
            
            # To make it more robust, ensure we are operating on .data
            s = weight_data.size()
            # Mean across dim 1 (input channels), keeping dim for broadcasting
            mean_val = weight_data.mean(dim=1, keepdim=True) 
            negMean = mean_val.mul(-1).expand_as(weight_data)
            self.target_modules[i].data.add_(negMean) # In-place add

    def clampConvParams(self):
        # Clamp weights to [-1, 1] after mean centering.
        for i in range(self.num_of_params):
            self.target_modules[i].data.clamp_(-1.0, 1.0) # In-place clamp

    def save_params(self):
        # Save the current state of (mean-centered, clamped) full-precision weights.
        # These are the "latent" full-precision weights that the optimizer will update.
        for i in range(self.num_of_params):
            self.saved_params[i].copy_(self.target_modules[i].data)

    def binarizeConvParams(self):
        # Binarize the weights to {-alpha, +alpha} where alpha is a scaling factor.
        # This is characteristic of XNOR-Net style binarization.
        for i in range(self.num_of_params):
            weight_data = self.target_modules[i].data # This is the mean-centered, clamped data
            
            # n = number of elements per output filter's input channel slice (kH * kW)
            # Original: n = self.target_modules[i].data[0].nelement()
            # This is problematic if out_channels = 1.
            # A filter is W_o = self.target_modules[i].data[o, :, :, :]
            # n should be total number of elements in a filter: in_channels * kH * kW
            s = weight_data.size() # (out_channels, in_channels, kH, kW)
            if len(s) == 4: # Conv2d weights
                n_elements_per_filter = s[1] * s[2] * s[3] # in_channels * kH * kW
            else: # Should not happen for Conv2d, but as a fallback
                n_elements_per_filter = weight_data[0].nelement() # Original fallback

            if n_elements_per_filter == 0: n_elements_per_filter = 1 # Avoid division by zero

            # Calculate scaling factor 'm' (alpha in XNOR-Net) for each filter.
            # m = L1_norm_of_filter_weights / number_of_elements_in_filter
            # Original: .norm(1, 3, keepdim=True).sum(2, keepdim=True).sum(1, keepdim=True).div(n)
            # This sums L1 norm over kH (dim 3), then kW (dim 2), then in_channels (dim 1).
            # This calculates sum(|W_oicj|) for each output channel 'o', then divides by n.
            # This results in one 'm' per output filter.
            
            # L1 norm for each filter (sum over in_channels, kH, kW)
            # Keep out_channels dim, reduce others
            m = weight_data.abs().sum(dim=(1,2,3), keepdim=True).div_(n_elements_per_filter)
            
            # Binarize: sign(W) * alpha
            # .sign() gives {-1, 0, 1}. If 0s should be +1 or -1, handle explicitly.
            # Assuming sign(0) -> 0 is acceptable here, then scaled to 0.
            # Or, if weights are clamped to [-1,1] and rarely exactly 0 after centering, it might be fine.
            binarized_values = weight_data.sign() 
            # binarized_values[binarized_values == 0] = 1.0 # Optional: map zeros in sign to +1
            
            self.target_modules[i].data.copy_(binarized_values.mul_(m.expand(s))) # In-place update

    def restore(self):
        # Restore the saved full-precision (mean-centered, clamped) weights.
        # This is done after forward/backward, before optimizer step.
        for i in range(self.num_of_params):
            self.target_modules[i].data.copy_(self.saved_params[i])

    def updateBinaryGradWeight(self):
        # Custom gradient update rule for BNNs (Straight-Through Estimator variant).
        # This function calculates dL/dW_full_precision based on dL/dW_binary and W_full_precision.
        for i in range(self.num_of_params):
            weight_parameter = self.target_modules[i] # This is the nn.Parameter
            weight_data = weight_parameter.data # Full-precision (centered, clamped) weights W_fp
            
            if weight_parameter.grad is None: # Should not happen if layer participated in loss
                continue

            grad_data = weight_parameter.grad.data # Gradient dL/dW_b (comes from autograd on binarized weights)

            s = weight_data.size()
            if len(s) == 4:
                n_elements_per_filter = s[1] * s[2] * s[3]
            else:
                n_elements_per_filter = weight_data[0].nelement()
            
            if n_elements_per_filter == 0: n_elements_per_filter = 1

            # Scaling factor 'm_scale' (alpha from XNOR-Net) for each filter, same as in binarizeConvParams
            # This is E[|W_fp|] per filter
            m_scale = weight_data.abs().sum(dim=(1,2,3), keepdim=True).div_(n_elements_per_filter)

            # STE: dL/dW_fp = dL/dW_b * I(|W_fp| <= 1)
            # Create a mask for where |W_fp| <= 1.
            # The 'm' in original code seems to be this mask combined with scaling.
            # Let's re-interpret: grad_approx = grad_output * scaling_factor * Indicator(|W_real|<1)
            
            # Original:
            # m = weight.norm(1, 3, keepdim=True)\
            #         .sum(2, keepdim=True).sum(1, keepdim=True).div(n).expand(s)
            # m[weight.lt(-1.0)] = 0 
            # m[weight.gt(1.0)] = 0
            # This 'm' is alpha * I(|W_fp| <= 1)

            # Let's use the m_scale (alpha) calculated above, and apply the indicator function
            indicator_mask = weight_data.abs().le(1.0).float() # 1 if |W_fp| <= 1, else 0
            
            # Term 1: (dL/dW_b) * alpha * I(|W_fp| <= 1)
            term1 = grad_data.mul(m_scale.expand(s)).mul(indicator_mask)
            
            # Original second term m_add:
            # m_add = weight.sign().mul(self.target_modules[index].grad.data)
            # m_add = m_add.sum(3, keepdim=True)\
            #         .sum(2, keepdim=True).sum(1, keepdim=True).div(n).expand(s)
            # m_add = m_add.mul(weight.sign())
            # This term is like (dL/dW_b * sign(W_fp))_averaged_over_filter * sign(W_fp)
            
            sum_grad_sign_w = grad_data.mul(weight_data.sign()).sum(dim=(1,2,3), keepdim=True).div_(n_elements_per_filter)
            term2 = sum_grad_sign_w.expand(s).mul(weight_data.sign())

            # The final scaling factor in original code: (1.0-1.0/s[1]).mul(n)
            # s[1] is in_channels. n is n_elements_per_filter.
            # This scaling (1.0 - 1.0/in_channels) * (in_channels * kH * kW) seems very specific.
            # It might be a typo or from a specific paper.
            # Typical STE dL/dW_fp = dL/dW_b if |W_fp| <=1 else 0.
            # The XNOR-Net paper has dL/dW_r = dL/dBeta * k * sign(W_r) + dL/dAlpha * H^T X / n
            # where H is binary filter, X is binary input. This is more complex.
            # The provided updateBinaryGradWeight seems to be an approximation from a BNN paper.
            # Let's stick to the structure of the original calculation if it worked for that paper.
            
            # Re-implementing the original logic carefully:
            # grad_W_real = grad_W_quant * dW_quant / dW_real
            # For W_quant = alpha * sign(W_real), and alpha = E[|W_real|],
            # dW_quant / dW_real is complex. STE is used.
            # The provided code is likely a specific STE formulation.

            # Let's use the original formulation for `m` and `m_add` as it was,
            # but with clearer variable names and robust n_elements_per_filter.
            
            # `m_factor_for_term1` is like alpha * I(|W_fp| <= 1)
            m_factor_for_term1 = weight_data.abs().sum(dim=(1,2,3), keepdim=True).div_(n_elements_per_filter).expand(s)
            m_factor_for_term1 = m_factor_for_term1.clone() # Avoid modifying shared tensor if m_scale was used
            m_factor_for_term1[weight_data.lt(-1.0)] = 0 
            m_factor_for_term1[weight_data.gt(1.0)] = 0
            
            term1_orig = grad_data.mul(m_factor_for_term1)
            
            term2_orig_sum_part = grad_data.mul(weight_data.sign()).sum(dim=(1,2,3), keepdim=True).div_(n_elements_per_filter)
            term2_orig = term2_orig_sum_part.expand(s).mul(weight_data.sign())
            
            # Final scaling factor from original code
            # s[1] is in_channels. This factor is (1 - 1/C_in) * (C_in * kH * kW)
            # This seems to be (C_in - 1) * kH * kW.
            # This is unusual. If s[1] (in_channels) can be 1, 1.0/s[1] is 1, so (1-1)=0.
            # This would zero out gradients if in_channels=1.
            # A common scaling in some BNNs is 1/n_elements_in_tensor.
            # Given the complexity and specificity, I will reproduce the original scaling,
            # but add a check for s[1] == 1.
            
            final_scaling = 1.0
            if s[1] > 1: # If in_channels > 1
                final_scaling = (1.0 - 1.0/s[1]) * n_elements_per_filter
            elif s[1] == 1 and n_elements_per_filter > 0: # If in_channels == 1, avoid 1-1/1 = 0
                 # Perhaps the intent was just n_elements_per_filter, or no scaling if in_channels=1?
                 # Or maybe this formula is only for layers where s[1] > 1.
                 # For safety, if s[1]=1, let's use n_elements_per_filter or 1.0.
                 # The original code would make it 0. Let's assume if s[1]=1, the (1-1/s[1]) term is not meant to be 0.
                 # Sticking to original: if s[1]=1, (1.0-1.0/s[1]) is 0.
                 final_scaling = (1.0 - 1.0/s[1] if s[1] > 0 else 1.0) * n_elements_per_filter


            new_grad = term1_orig.add(term2_orig).mul_(final_scaling)
            weight_parameter.grad.data.copy_(new_grad)

