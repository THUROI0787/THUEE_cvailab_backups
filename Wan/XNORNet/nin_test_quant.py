from __future__ import absolute_import, division, print_function

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim # Not strictly needed for test, but criterion might be
import copy # For deep copying model if needed, though we'll modify in place for this

# Assuming data_loaders.py and util.py are in the same directory or accessible
import data_loaders
import util # For BinOp
from models import nin # Assuming models/nin.py exists and defines Net

def print_model_statistics(model, stage_name="Model"):
    """
    Prints Min, Max, Mean, and Median for each parameter in the model.
    """
    print(f"\n==> {stage_name} Parameter Statistics:")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad: # Only learnable parameters
                min_val = param.data.min().item()
                max_val = param.data.max().item()
                mean_val = param.data.mean().item()
                median_val = param.data.median().item()
                print(f"  Layer: {name} (Shape: {param.shape})")
                print(f"    Min: {min_val:.6f}, Max: {max_val:.6f}, Mean: {mean_val:.6f}, Median: {median_val:.6f}")
    print(f"==> End of {stage_name} Parameter Statistics\n")

def quantize_tensor_asymmetric(tensor_data, num_bits=4, clip_percentile=None):
    """
    Performs per-tensor asymmetric uniform quantization on a single tensor,
    with optional percentile clipping for range determination.
    (Copied from previous interactions, ensure this is the version you're using)
    """
    if tensor_data is None:
        return None
        
    original_dtype = tensor_data.dtype
    # Ensure tensor_data is float for quantile and calculations
    tensor_data_float = tensor_data.float()

    if clip_percentile is not None and not (0 < clip_percentile < 50):
        raise ValueError("clip_percentile must be between 0 and 50 (exclusive of 0).")

    if clip_percentile is not None:
        flat_tensor = tensor_data_float.flatten()
        if flat_tensor.numel() == 0: return tensor_data # Empty tensor
        lower_percentile_val = clip_percentile
        upper_percentile_val = 100 - clip_percentile
        try:
            min_val = torch.quantile(flat_tensor, lower_percentile_val / 100.0)
            max_val = torch.quantile(flat_tensor, upper_percentile_val / 100.0)
        except AttributeError: 
            sorted_tensor = torch.sort(flat_tensor)[0]
            min_idx = int(len(sorted_tensor) * lower_percentile_val / 100.0)
            max_idx = int(len(sorted_tensor) * upper_percentile_val / 100.0) -1 
            max_idx = max(min_idx +1, max_idx) 
            if len(sorted_tensor) == 0: return tensor_data
            min_val = sorted_tensor[min_idx] if len(sorted_tensor) > min_idx else sorted_tensor[0] if len(sorted_tensor)>0 else torch.tensor(0.0)
            max_val = sorted_tensor[max_idx] if len(sorted_tensor) > max_idx else sorted_tensor[-1] if len(sorted_tensor)>0 else torch.tensor(0.0)
        eff_min_val = min_val
        eff_max_val = max_val
    else: 
        if tensor_data_float.numel() == 0: return tensor_data
        eff_min_val = tensor_data_float.min()
        eff_max_val = tensor_data_float.max()

    num_levels = 2**num_bits

    if eff_min_val.item() == eff_max_val.item():
        return torch.full_like(tensor_data, eff_min_val.item(), dtype=original_dtype)

    scale = (eff_max_val - eff_min_val) / (num_levels - 1)
    
    if scale.item() < 1e-9: 
        return torch.full_like(tensor_data, ((eff_min_val + eff_max_val) / 2).item(), dtype=original_dtype)

    quantized_int = torch.round((tensor_data_float - eff_min_val) / scale)
    quantized_int = torch.clamp(quantized_int, 0, num_levels - 1)
    dequantized_param = eff_min_val + quantized_int * scale
    
    return dequantized_param.to(original_dtype)


def quantize_specific_conv_layers(model, layer_indices_in_xnor, num_bits, clip_percentile):
    """
    Quantizes weights and biases of specified nn.Conv2d layers within model.xnor.
    """
    print(f"\n==> Quantizing specific Conv2d layers to {num_bits}-bit (Clip: {clip_percentile}%):")
    if not hasattr(model, 'xnor_01') or not isinstance(model.xnor_01, nn.Sequential):
        print("Error: model does not have 'xnor' attribute or it's not nn.Sequential.")
        return

    with torch.no_grad():
        for layer_idx in layer_indices_in_xnor:
            try:
                layer = model.xnor_01[layer_idx]
                if isinstance(layer, nn.Conv2d):
                    print(f"  Quantizing parameters for layer: model.xnor[{layer_idx}] ({type(layer).__name__})")
                    
                    # Quantize weight
                    if layer.weight is not None:
                        print(f"    Original weight stats: Min={layer.weight.data.min().item():.4f}, Max={layer.weight.data.max().item():.4f}")
                        quantized_weight = quantize_tensor_asymmetric(layer.weight.data, num_bits, clip_percentile)
                        layer.weight.data.copy_(quantized_weight)
                        print(f"    Quantized weight stats: Min={layer.weight.data.min().item():.4f}, Max={layer.weight.data.max().item():.4f}")

                    # Quantize bias
                    # if layer.bias is not None:
                    #     print(f"    Original bias stats: Min={layer.bias.data.min().item():.4f}, Max={layer.bias.data.max().item():.4f}")
                    #     quantized_bias = quantize_tensor_asymmetric(layer.bias.data, num_bits, clip_percentile)
                    #     layer.bias.data.copy_(quantized_bias)
                    #     print(f"    Quantized bias stats: Min={layer.bias.data.min().item():.4f}, Max={layer.bias.data.max().item():.4f}")
                else:
                    print(f"Warning: Layer at model.xnor[{layer_idx}] is not nn.Conv2d, it's {type(layer).__name__}. Skipping.")
            except IndexError:
                print(f"Error: Index {layer_idx} out of bounds for model.xnor (length {len(model.xnor)}).")
            except Exception as e:
                print(f"Error quantizing layer model.xnor[{layer_idx}]: {e}")
    print("==> Specific layer N-bit quantization complete.\n")


def evaluate(model, testloader, criterion, bin_op, device):
    """
    Evaluates the given model on the test dataset.
    """
    model.eval()
    test_loss = 0
    correct = 0
    total_samples = 0

    if bin_op:
        print("==> Binarizing weights for evaluation (within evaluate function)...")
        bin_op.binarization() 
    
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(testloader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            loss = criterion(output, target)
            test_loss += loss.item() * data.size(0) 

            pred = output.argmax(dim=1, keepdim=True) 
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_samples += data.size(0)

            if batch_idx > 0 and batch_idx % 50 == 0: # Avoid printing for batch 0 if it's small
                print(f"  Batch {batch_idx}/{len(testloader)}")
            
    if bin_op:
        print("==> Restoring full-precision weights (within evaluate function)...")
        bin_op.restore() 
    
    avg_loss = test_loss / total_samples if total_samples > 0 else 0
    accuracy = 100. * correct / total_samples if total_samples > 0 else 0

    print(f'\nTest Set Results:')
    print(f'  Average loss: {avg_loss:.4f}')
    print(f'  Accuracy: {correct}/{total_samples} ({accuracy:.2f}%)')
    
    return accuracy, avg_loss

# --- Main Execution ---
if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Binary Neural Network Evaluation Script')
    parser.add_argument('--checkpoint_path', type=str, default='ckpt/bin01_0.pth',
                        help='Path to the model checkpoint file')
    parser.add_argument('--arch', type=str, default='nin',
                        help='Network architecture (default: nin, should match checkpoint)')
    parser.add_argument('--flag', type=int, default=0, # Defaulting to 0 for flag as per user's nin.py
                        help='Flag for nin.Net model variant (must match trained model)')
    parser.add_argument('--cpu', action='store_true',
                        help='Set if only CPU is available')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Input batch size for testing')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=1,
                        help='Random seed (for consistency, though less critical for test)')
    
    # New arguments for quantizing first and last Conv2d layers
    parser.add_argument('--quantize_ends', action='store_true',
                        help='Enable N-bit quantization for the first and last Conv2d layers.')
    parser.add_argument('--n_bits_ends', type=int, default=4, choices=[1, 2, 3, 4, 10, 32],
                        help='Number of bits (1-4) for quantizing first/last Conv2d layers.')
    parser.add_argument('--clip_ends_percentile', type=float, default=None,
                        help='Percentile for clipping quantization range of first/last Conv2d layers (e.g., 1.0 for 1st-99th).')


    args = parser.parse_args()
    print('==> Evaluation Options:', args)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"==> Using device: {device}")

    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    print('==> Preparing data...')
    try:
        _, val_dataset = data_loaders.build_cifar() 
        if val_dataset is None:
            raise ValueError("Validation dataset not loaded properly by data_loaders.build_cifar()")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        exit(1)
        
    testloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True if device.type == 'cuda' else False
    )
    print(f"Test data loaded: {len(val_dataset)} samples.")

    print(f'==> Building model {args.arch}...')
    if args.arch == 'nin':
        try:
            model = nin.Net_01() 
        except TypeError as e:
            print(f"Error initializing nin.Net with flag '{args.flag}': {e}")
            exit(1)
    else:
        raise Exception(f'{args.arch} is currently not supported')

    if os.path.isfile(args.checkpoint_path):
        print(f'==> Loading checkpoint from {args.checkpoint_path} ...')
        try:
            checkpoint = torch.load(args.checkpoint_path, map_location=device)
            # Prefer 'state_dict' if it exists, otherwise assume checkpoint is the state_dict itself
            checkpoint_state_dict = checkpoint.get('state_dict', checkpoint) 
            
            # Current model's state_dict
            model_state_dict = model.state_dict()
            
            # Filter checkpoint_state_dict to include only keys present in model_state_dict
            # and also handle 'module.' prefix from DataParallel saved models.
            filtered_state_dict = {}
            for k_ckpt, v_ckpt in checkpoint_state_dict.items():
                k_model = k_ckpt[7:] if k_ckpt.startswith('module.') else k_ckpt # Remove 'module.' prefix
                
                if k_model in model_state_dict:
                    if model_state_dict[k_model].shape == v_ckpt.shape:
                        filtered_state_dict[k_model] = v_ckpt
                    else:
                        print(f"    Warning: Shape mismatch for layer {k_model}. "
                              f"Checkpoint shape: {v_ckpt.shape}, Model shape: {model_state_dict[k_model].shape}. Skipping.")
                # else: # This part is implicitly handled by strict=False if we don't print warnings for extra keys
                #     print(f"    Warning: Parameter {k_model} found in checkpoint but not in current model. Skipping.")

            if not filtered_state_dict:
                print("    Warning: No matching parameters found between checkpoint and model. Model parameters will not be loaded from checkpoint.")
            else:
                # Use strict=False to allow loading even if model has keys not in filtered_state_dict
                # (e.g., if model is a superset or has newly initialized parts not in checkpoint)
                # and to ignore keys in filtered_state_dict that might somehow still not match after our filtering
                # (though our filtering should prevent the latter for keys that *are* passed).
                # The primary goal of strict=False after filtering is to be robust.
                model.load_state_dict(filtered_state_dict, strict=False)
                print("Checkpoint loaded successfully (non-strict loading).")
                
                # Count how many layers were actually loaded
                loaded_layers_count = len(filtered_state_dict)
                model_layers_count = len(model_state_dict)
                print(f"    Loaded {loaded_layers_count} / {model_layers_count} matching parameters.")
                if loaded_layers_count < model_layers_count:
                    print("    Note: Some model parameters were not found in the checkpoint and remain initialized.")


            if 'best_acc' in checkpoint: # Check if 'best_acc' key exists in the original checkpoint dictionary
                 print(f"  Checkpoint's original best accuracy (during its training): {checkpoint['best_acc']:.2f}%")

        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            exit(1)
    else:
        print(f"Error: Checkpoint file not found at {args.checkpoint_path}")
        exit(1)

    model.to(device)

    # --- Print Initial Model Parameter Statistics (after loading checkpoint) ---
    # print_model_statistics(model, stage_name="Original Checkpoint")

    # --- Selectively Quantize First and Last Conv2d Layers (if requested) ---
    if args.quantize_ends:
        # Based on the nin.Net structure provided (flag=0 version):
        # First Conv2d is at model.xnor[0]
        # Last Conv2d (before final AvgPool) is at model.xnor[12]
        # These indices assume the nn.Sequential `self.xnor` directly contains these layers.
        first_last_conv_indices = [0] 
        quantize_specific_conv_layers(model, first_last_conv_indices, 
                                      args.n_bits_ends, args.clip_ends_percentile)
        
        # --- Print Model Parameter Statistics (after N-bit quantizing ends) ---
        print_model_statistics(model, stage_name=f"After {args.n_bits_ends}-bit Quantizing Ends")


    criterion = nn.CrossEntropyLoss()
    bin_op = None
    try:
        if any(isinstance(m, nin.BinConv2d) for m in model.modules()):
            print("==> Model contains binarized layers, setting up Binarization Operator...")
            bin_op = util.BinOp(model)
            print("BinOp initialized.")
        else:
            print("==> Model does not appear to use BinConv2d layers requiring BinOp.")
    except AttributeError:
        print("Warning: nin.BinConv2d not found. Assuming no BinOp needed.")
    except Exception as e:
        print(f"Error initializing BinOp: {e}")

    print("==> Starting evaluation...")
    evaluate(model, testloader, criterion, bin_op, device)
    
    print("==> Evaluation finished.")
