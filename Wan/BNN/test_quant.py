# python test_quant.py --ckpt vgg0 --quant_type 4bit_asym --num_quant_bits 2 --q_clip_percentile 2

import argparse
import os
import torch
import torch.nn as nn
import torch.nn.parallel
from models.vgg import vgg0
import data_loaders
from functions import seed_all
import copy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("cpu") # Per your current code

# quantize_tensor_asymmetric 保持不变，因为它用于 N-bit 量化
def quantize_tensor_asymmetric(tensor_data, num_bits=4, clip_percentile=None):
    if clip_percentile is not None and not (0 < clip_percentile < 50):
        raise ValueError("clip_percentile must be between 0 and 50 (exclusive of 0).")
    if clip_percentile is not None:
        flat_tensor = tensor_data.flatten()
        lower_percentile = clip_percentile
        upper_percentile = 100 - clip_percentile
        try:
            min_val = torch.quantile(flat_tensor, lower_percentile / 100.0)
            max_val = torch.quantile(flat_tensor, upper_percentile / 100.0)
        except AttributeError: 
            sorted_tensor = torch.sort(flat_tensor)[0]
            min_idx = int(len(sorted_tensor) * lower_percentile / 100.0)
            max_idx = int(len(sorted_tensor) * upper_percentile / 100.0) -1 
            max_idx = max(min_idx +1, max_idx) 
            min_val = sorted_tensor[min_idx]
            max_val = sorted_tensor[max_idx]
        eff_min_val = min_val
        eff_max_val = max_val
    else: 
        eff_min_val = tensor_data.min()
        eff_max_val = tensor_data.max()
    num_levels = 2**num_bits
    if eff_min_val == eff_max_val:
        return torch.full_like(tensor_data, eff_min_val.item())
    scale = (eff_max_val - eff_min_val) / (num_levels - 1)
    if scale < 1e-9: 
        return torch.full_like(tensor_data, ((eff_min_val + eff_max_val) / 2).item())
    quantized_int = torch.round((tensor_data - eff_min_val) / scale)
    quantized_int = torch.clamp(quantized_int, 0, num_levels - 1)
    dequantized_param = eff_min_val + quantized_int * scale
    return dequantized_param

def quantize_model_params(model, num_bits=4, quant_type="4bit_asym", clip_percentile=None):
    if quant_type == "4bit_asym":
        print(f"\nQuantizing model parameters to {num_bits}-bit (asymmetric uniform" +
              (f" with {clip_percentile}% percentile clipping" if clip_percentile is not None else "") + ")...")
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    # min_orig = param.data.min().item()
                    # max_orig = param.data.max().item()
                    # mean_orig = param.data.mean().item()
                    # median_orig = param.data.median().item()
                    # print(f"  Parameter: {name} (Shape: {param.shape})")
                    # print(f"    Before Quantization: Min={min_orig:.6f}, Max={max_orig:.6f}, Mean={mean_orig:.6f}, Median={median_orig:.6f}")
                    dequantized_data = quantize_tensor_asymmetric(param.data, num_bits, clip_percentile)
                    param.data.copy_(dequantized_data)
        print(f"\nModel {num_bits}-bit asymmetric quantization complete.")
    # --- Delegate to new binarization functions if type matches ---
    elif quant_type == "weights_sign":
        binarize_weights_sign(model, clip_percentile=clip_percentile) # Pass clip_percentile
    elif quant_type == "all_zero_one":
        # For all_zero_one, the threshold is now adaptive if clip_percentile is given
        # The binarization_threshold_zero_one from args will be ignored if clip_percentile is set for this type
        binarize_all_params_zero_one(model, clip_percentile=clip_percentile) # Pass clip_percentile
    else:
        print(f"Warning: Quantization type '{quant_type}' not recognized in quantize_model_params. No quantization applied.")


def binarize_weights_sign(model, clip_percentile=None, use_clipped_stats_for_alpha=False):
    """
    Binarizes model WEIGHTS to {-1, 1}.
    If clip_percentile is provided and use_clipped_stats_for_alpha is True,
    it calculates a scaling factor alpha from the clipped distribution's mean absolute value.
    """
    clip_info = f" with {clip_percentile}% percentile clipping for alpha" if clip_percentile and use_clipped_stats_for_alpha else ""
    print(f"\nBinarizing model WEIGHTS to {{-1, 1}} using sign function{clip_info}...")
    
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'weight' in name: # Target only parameters named 'weight'
                # print(f"  Binarizing weight: {name} of shape {param.shape}")
                
                original_data = param.data.clone() # Keep original for stats or alpha calculation
                
                # Calculate alpha (scaling factor) if requested
                alpha = 1.0
                if clip_percentile is not None and use_clipped_stats_for_alpha:
                    flat_tensor = original_data.flatten()
                    lower_p = clip_percentile
                    upper_p = 100 - clip_percentile
                    try:
                        min_clip = torch.quantile(flat_tensor, lower_p / 100.0)
                        max_clip = torch.quantile(flat_tensor, upper_p / 100.0)
                    except AttributeError:
                        sorted_tensor = torch.sort(flat_tensor)[0]
                        min_idx = int(len(sorted_tensor) * lower_p / 100.0)
                        max_idx = int(len(sorted_tensor) * upper_p / 100.0) -1
                        max_idx = max(min_idx +1, max_idx)
                        min_clip = sorted_tensor[min_idx]
                        max_clip = sorted_tensor[max_idx]
                    
                    # Create a mask for values within the clipped range
                    clipped_data_mask = (original_data >= min_clip) & (original_data <= max_clip)
                    # Calculate mean absolute value of the *values within the clipped range*
                    # This is one way to define alpha. Another is E[|W|] for the whole layer.
                    # alpha = torch.mean(torch.abs(original_data[clipped_data_mask]))
                    # A simpler alpha: mean absolute value of the entire original tensor for this layer
                    alpha = torch.mean(torch.abs(original_data))
                    if alpha < 1e-9 : alpha = 1.0 # Avoid alpha being zero
                    # print(f"    Calculated alpha for {name}: {alpha.item():.4f}")


                binary_param = torch.sign(original_data) # Binarize original data
                binary_param[binary_param == 0] = 1.0    # Map exact zeros to 1.0
                
                param.data.copy_(alpha * binary_param) # Apply scaling factor alpha
                
            # else:
                # print(f"  Skipping (bias or other): {name}")
    print("Model weight {-1,1} binarization complete.")


def binarize_all_params_zero_one(model, fixed_threshold=None, clip_percentile=None, threshold_mode='median'):
    """
    Binarizes ALL parameters (weights and biases) of a model to {0, 1}.
    If clip_percentile is given, the threshold is determined adaptively from the
    clipped distribution's mean or median. Otherwise, fixed_threshold is used.
    """
    adaptive_info = ""
    if clip_percentile is not None:
        adaptive_info = f" with adaptive threshold from {clip_percentile}% clipped {threshold_mode}"
    elif fixed_threshold is not None:
        adaptive_info = f" with fixed threshold = {fixed_threshold}"
    else: # Default to fixed threshold 0 if neither is provided
        fixed_threshold = 0.0
        adaptive_info = f" with fixed threshold = {fixed_threshold}"

    print(f"\nBinarizing ALL model parameters to {{0, 1}}{adaptive_info}...")
    
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                current_threshold = fixed_threshold # Default
                
                if clip_percentile is not None:
                    flat_tensor = param.data.flatten()
                    lower_p = clip_percentile
                    upper_p = 100 - clip_percentile
                    try:
                        min_clip = torch.quantile(flat_tensor, lower_p / 100.0)
                        max_clip = torch.quantile(flat_tensor, upper_p / 100.0)
                    except AttributeError:
                        sorted_tensor = torch.sort(flat_tensor)[0]
                        min_idx = int(len(sorted_tensor) * lower_p / 100.0)
                        max_idx = int(len(sorted_tensor) * upper_p / 100.0) -1
                        max_idx = max(min_idx +1, max_idx)
                        min_clip = sorted_tensor[min_idx]
                        max_clip = sorted_tensor[max_idx]
                    
                    # Consider only the values within the clipped range for threshold calculation
                    clipped_data_mask = (param.data >= min_clip) & (param.data <= max_clip)
                    data_for_threshold_calc = param.data[clipped_data_mask]
                    
                    if data_for_threshold_calc.numel() > 0: # Ensure there's data after clipping
                        if threshold_mode == 'mean':
                            current_threshold = data_for_threshold_calc.mean().item()
                        elif threshold_mode == 'median':
                            current_threshold = data_for_threshold_calc.median().item()
                        else: # Default to median if mode is unknown
                            current_threshold = data_for_threshold_calc.median().item()
                        # print(f"    Adaptive threshold for {name} ({threshold_mode}): {current_threshold:.4f}")
                    # else:
                        # print(f"    Warning: No data left after clipping for {name}. Using fixed_threshold or default.")
                        # current_threshold will remain fixed_threshold (or its default 0.0)
                
                # print(f"  Binarizing {name} of shape {param.shape} to {{0,1}} using threshold {current_threshold:.4f}")
                binary_param = (param.data > current_threshold).float()
                param.data.copy_(binary_param)
                
    print("Model {0,1} binarization complete.")


def evaluate_model(model_path, test_loader, num_classes, batch_size_eval,
                   quantization_type="none",
                   num_quant_bits=4,
                   q_clip_percentile=None,
                   bin_fixed_threshold_zero_one=0.0, # Renamed for clarity
                   bin_threshold_mode_zero_one='median', # For adaptive threshold of {0,1}
                   bin_use_clipped_alpha_sign=True # For {-1,1} alpha scaling
                   ):
    eval_mode_str = quantization_type.upper()
    if quantization_type == "none": eval_mode_str = "FULL-PRECISION"
    
    print(f"Loading model from: {model_path} for {eval_mode_str} evaluation")
    # ... (rest of initial prints) ...

    model_orig = vgg0(num_classes=num_classes) # Make sure vgg0 is correct

    try:
        checkpoint = torch.load(model_path, map_location=device)
        model_orig.load_state_dict(checkpoint)
        print("Original model loaded successfully.")
    except FileNotFoundError: # ... (error handling) ...
        return None
    except Exception as e: # ... (error handling) ...
        return None

    model_to_eval = copy.deepcopy(model_orig)

    applied_quant_str = "Full-Precision"
    if quantization_type == "4bit_asym":
        # This now calls the main quantize_model_params which handles N-bit
        quantize_model_params(model_to_eval, num_bits=num_quant_bits, 
                              quant_type="4bit_asym", clip_percentile=q_clip_percentile)
        clip_info = f" (Clip: {q_clip_percentile}%)" if q_clip_percentile is not None else ""
        applied_quant_str = f"{num_quant_bits}-bit Asymmetric{clip_info}"
    
    elif quantization_type == "weights_sign":
        binarize_weights_sign(model_to_eval, clip_percentile=q_clip_percentile, 
                              use_clipped_stats_for_alpha=bin_use_clipped_alpha_sign)
        clip_info = f" (Clip for alpha: {q_clip_percentile}%)" if q_clip_percentile and bin_use_clipped_alpha_sign else ""
        applied_quant_str = f"Weights Binarized (sign {-1,1}){clip_info}"
    
    elif quantization_type == "all_zero_one":
        binarize_all_params_zero_one(model_to_eval, 
                                     fixed_threshold=bin_fixed_threshold_zero_one, 
                                     clip_percentile=q_clip_percentile,
                                     threshold_mode=bin_threshold_mode_zero_one)
        clip_info = f" (Clip for threshold: {q_clip_percentile}%, Mode: {bin_threshold_mode_zero_one})" if q_clip_percentile else f" (Fixed Th: {bin_fixed_threshold_zero_one})"
        applied_quant_str = f"All Params Binarized ({{0,1}}){clip_info}"
    
    elif quantization_type != "none": # ... (fallback) ...
        applied_quant_str = "Full-Precision (fallback)"

    # ... (rest of evaluation loop: model_to_eval.to(device), model_to_eval.eval(), etc.)
    model_to_eval.to(device)
    model_to_eval.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model_to_eval(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            if (batch_idx + 1) % 50 == 0:
                current_acc = 100. * correct / total
                print(f"Batch {batch_idx + 1}/{len(test_loader)}\tCurrent Accuracy: {current_acc:.3f}%")
    final_acc = 100. * correct / total
    print(f"\n--- Test Results ({applied_quant_str}) ---") # ... (print results) ...
    print(f"Model: {model_path}")
    print(f"Total samples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {final_acc:.3f}%")
    results_filename = "test_accuracy_results.txt"
    with open(results_filename, "a") as f:
        f.write(f"Model: {model_path}, Type: {applied_quant_str}, Accuracy: {final_acc:.3f}%\n")
    print(f"Results appended to {results_filename}")
    return final_acc


if __name__ == '__main__':
    parser_test = argparse.ArgumentParser(description='PyTorch Model Evaluation Script with Quantization Options')
    # ... (之前的 argparse 参数: --ckpt, --ckpt_dir, --data_workers, --batch_size_eval, --num_classes, --seed) ...
    parser_test.add_argument('--ckpt', type=str, required=True, help='Checkpoint name')
    parser_test.add_argument('--ckpt_dir', type=str, default="ckpt", help='Checkpoint directory')
    parser_test.add_argument('--data_workers', default=4, type=int, help='Data loading workers')
    parser_test.add_argument('--batch_size_eval', default=128, type=int, help='Batch size for evaluation')
    parser_test.add_argument('--num_classes', default=10, type=int, help='Number of classes')
    parser_test.add_argument('--seed', default=42, type=int, help='Seed for reproducibility')
    
    parser_test.add_argument('--quant_type',
                             default="none", 
                             type=str,
                             choices=["none", "4bit_asym", "weights_sign", "all_zero_one"],
                             help='Type of quantization/binarization to apply.')
    parser_test.add_argument('--num_quant_bits',
                             default=4, type=int,
                             help='Number of bits for N-bit quantization (used if quant_type is "4bit_asym").')
    parser_test.add_argument('--q_clip_percentile',
                             default=None, type=float,
                             help='Percentile for clipping range (e.g., 1.0 for 1st-99th). Affects N-bit quant and adaptive thresholds for 1-bit.')
    
    # Specific for binarize_all_params_zero_one
    parser_test.add_argument('--bin_fixed_th_zero_one',
                             default=0.0, type=float,
                             help='Fixed threshold for "all_zero_one" binarization if not using adaptive threshold via q_clip_percentile.')
    parser_test.add_argument('--bin_thresh_mode_zero_one',
                             default='median', type=str, choices=['mean', 'median'],
                             help='Statistic (mean or median of clipped data) to use for adaptive threshold in "all_zero_one" binarization when q_clip_percentile is set.')

    # Specific for binarize_weights_sign
    parser_test.add_argument('--bin_use_clipped_alpha_sign',
                             action='store_true', # Default is False
                             help='If set, use q_clip_percentile to calculate a scaling alpha for "weights_sign" binarization.')


    args_test = parser_test.parse_args()

    if args_test.seed is not None:
        seed_all(args_test.seed) # Assuming seed_all is defined

    # ... (Dataloader setup - assuming data_loaders.build_cifar() exists) ...
    try:
        _, test_dataset = data_loaders.build_cifar()
    except Exception as e:
        print(f"Error loading dataset: {e}")
        exit()
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args_test.batch_size_eval, shuffle=False,
        num_workers=args_test.data_workers, pin_memory=True
    )
    print("Test data loaded successfully.")


    checkpoint_path = os.path.join(args_test.ckpt_dir, args_test.ckpt + '.pth')
    if not os.path.exists(checkpoint_path): # ... (checkpoint existence check) ...
        print(f"Error: Checkpoint file not found at {checkpoint_path}")
        exit()

    # --- Refactor quantize_model_params to be a dispatcher ---
    # The `quantize_model_params` now only handles N-bit.
    # Binarization functions are called directly from `evaluate_model`.
    # So, we need to adjust how `evaluate_model` calls these or modify `quantize_model_params`.
    # My `evaluate_model` already calls the specific binarization functions.
    
    print(f"\n" + "="*30 + f" Evaluating with Quantization Type: {args_test.quant_type.upper()} " + "="*30)
    evaluate_model(
        model_path=checkpoint_path,
        test_loader=test_loader,
        num_classes=args_test.num_classes,
        batch_size_eval=args_test.batch_size_eval,
        quantization_type=args_test.quant_type,
        num_quant_bits=args_test.num_quant_bits,
        q_clip_percentile=args_test.q_clip_percentile,
        bin_fixed_threshold_zero_one=args_test.bin_fixed_th_zero_one,
        bin_threshold_mode_zero_one=args_test.bin_thresh_mode_zero_one,
        bin_use_clipped_alpha_sign=args_test.bin_use_clipped_alpha_sign
    )

    print("\nAll evaluations finished.")