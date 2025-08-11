# python nin_test.py --ckpt bin01_0 --flag 1
# python nin_test.py --ckpt nin_small --flag 3 

from __future__ import absolute_import, division, print_function

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim # Not strictly needed for test, but criterion might be
# Assuming data_loaders.py and util.py are in the same directory or accessible
import data_loaders
import util # For BinOp
from models import nin # Assuming models/nin.py exists and defines Net
import random
from torchsummary import summary


def print_model_statistics(model):
    """
    Prints Min, Max, Mean, and Median for each parameter in the model.
    """
    print("\n==> Model Parameter Statistics (before any runtime binarization):")
    # print(f"\n==> {stage_name} Parameter Statistics:")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad: # Only learnable parameters
                min_val = param.data.min().item()
                max_val = param.data.max().item()
                mean_val = param.data.mean().item()
                median_val = param.data.median().item()
                print(f"  Layer: {name} (Shape: {param.shape})")
                # print(f"    Min: {min_val:.6f}, Max: {max_val:.6f}, Mean: {mean_val:.6f}, Median: {median_val:.6f}")
    
def evaluate(model, testloader, criterion, bin_op, device):
    """
    Evaluates the given model on the test dataset.
    """
    model.eval()
    test_loss = 0
    correct = 0
    total_samples = 0

    # Binarize weights for evaluation
    if bin_op:
        print("==> Binarizing weights for evaluation...")
        bin_op.binarization() 
    
    with torch.no_grad(): # Disable gradient calculation for testing
        for batch_idx, (data, target) in enumerate(testloader):
            # print(data.shape)
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            loss = criterion(output, target)
            test_loss += loss.item() * data.size(0) # Accumulate total loss

            pred = output.argmax(dim=1, keepdim=True) 
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_samples += data.size(0)

            if batch_idx % 50 == 0:
                print(f"  Batch {batch_idx}/{len(testloader)}")
            
    # Restore full-precision weights after evaluation
    if bin_op:
        print("==> Restoring full-precision weights...")
        bin_op.restore() 
    
    avg_loss = test_loss / total_samples
    accuracy = 100. * correct / total_samples

    print(f'\nTest Set Results:')
    print(f'  Average loss: {avg_loss:.4f}')
    print(f'  Accuracy: {correct}/{total_samples} ({accuracy:.2f}%)')
    
    return accuracy, avg_loss

# --- Main Execution ---
if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Binary Neural Network Evaluation Script')
    parser.add_argument('--ckpt', type=str, required=True, help='Checkpoint name')
    parser.add_argument('--ckpt_dir', type=str, default="ckpt", help='Checkpoint directory')
    parser.add_argument('--arch', type=str, default='nin',
                        help='Network architecture (default: nin, should match checkpoint)')
    parser.add_argument('--flag', type=int, required=True, default=None, # Default to None as in training script
                        help='Flag for nin.Net model variant (must match trained model)')
    parser.add_argument('--cpu', action='store_true',
                        help='Set if only CPU is available')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Input batch size for testing')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of data loading workers')
    parser.add_argument('--summary', action='store_true', help='whether use torch summary')
    parser.add_argument('--seed', type=int, default=1,
                        help='Random seed (for consistency, though less critical for test)')

    args = parser.parse_args()
    print('==> Evaluation Options:', args)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"==> Using device: {device}")

    # Set seed for reproducibility (e.g. if dataset shuffling was on, though usually not for test)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(args.seed)

    # Prepare data
    print('==> Preparing data...')
    try:
        # Assuming build_cifar returns (train_dataset, val_dataset)
        # We only need val_dataset for testing
        _, val_dataset = data_loaders.build_cifar() 
        if val_dataset is None:
            raise ValueError("Validation dataset not loaded properly by data_loaders.build_cifar()")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure 'data_loaders.py' and its 'build_cifar' function are correct.")
        exit(1)
        
    testloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, # Shuffle is False for testing
        num_workers=args.num_workers, pin_memory=True if device.type == 'cuda' else False
    )
    print(f"Test data loaded: {len(val_dataset)} samples.")

    # Define model
    print(f'==> Building model {args.arch}...')
    if args.arch == 'nin':
        # IMPORTANT: This assumes your nin.Net class in models/nin.py
        # correctly accepts an optional 'flag' argument.
        # The `Net` class in the Canvas "models/nin.py (Last Conv as BinConv2d)"
        # currently does NOT accept a flag. You might need to update it.
        try:
            if args.flag == 0:
                model = nin.Net_00()
            elif args.flag == 1:
                model = nin.Net_01()
            elif args.flag == 2:
                model = nin.Net_11()
            elif args.flag == 3:
                model = nin.Net_small()
            elif args.flag == 4:
                model = nin.Net_small2()
            elif args.flag == 5:
                model = nin.Net_mid()
        except TypeError as e:
            print(f"Error initializing nin.Net with flag '{args.flag}': {e}")
            print("Please ensure your 'models.nin.Net' class constructor accepts a 'flag' argument or adjust the script.")
            exit(1)
    else:
        raise Exception(f'{args.arch} is currently not supported')

    # Load pretrained model
    checkpoint_path = os.path.join(args.ckpt_dir, args.ckpt + '.pth')
    if os.path.isfile(checkpoint_path):
        print(f'==> Loading checkpoint from {checkpoint_path} ...')
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # Handle state_dict from DataParallel or single GPU
            state_dict = checkpoint.get('state_dict', checkpoint) # Check if 'state_dict' key exists

            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k # remove `module.` prefix
                new_state_dict[name] = v
            
            model.load_state_dict(new_state_dict)
            print("Checkpoint loaded successfully.")
            if 'best_acc' in checkpoint:
                 print(f"  Checkpoint's best accuracy (during its training): {checkpoint['best_acc']:.2f}%")

        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            print("Please check the checkpoint file and model architecture.")
            exit(1)
    else:
        print(f"Error: Checkpoint file not found at {checkpoint_path}")
        print("Please provide a valid path to a trained model checkpoint.")
        exit(1)

    model.to(device)
    print_model_statistics(model)
    # Define criterion (loss function)
    criterion = nn.CrossEntropyLoss()

    # Define the binarization operator
    # This is crucial if your model relies on it during forward pass or for specific weight states
    bin_op = None
    try:
        # Check if the model uses binarization that requires BinOp
        # This check is heuristic; a more robust way is if your model explicitly needs it.
        if any(isinstance(m, nin.BinConv2d) for m in model.modules()): # Assuming BinConv2d is the binarized layer type
            print("==> Model contains binarized layers, setting up Binarization Operator...")
            bin_op = util.BinOp(model) # Ensure util.BinOp is correctly defined
            print("BinOp initialized.")
        else:
            print("==> Model does not appear to use BinConv2d layers requiring BinOp for this test script's eval logic.")
    except AttributeError: # If nin.BinConv2d doesn't exist
        print("Warning: nin.BinConv2d not found. Assuming no special binarization op needed for test or util.BinOp handles it.")
    except Exception as e:
        print(f"Error initializing BinOp: {e}")
        print("If your model is a BNN, ensure 'util.py' and 'BinOp' class are correct.")
        # Not exiting here, as some models might be testable without it if weights are already binarized.

    # Start evaluation
    if args.summary:
        print("\n==> Model Summary (using torchsummary):")
        # For MNIST, input_size = (channels, height, width)
        # Batch size is handled by the summary function itself.
        summary(model, input_size=(3, 32, 32), device=device.type)
        
    print("==> Starting evaluation...")
    evaluate(model, testloader, criterion, bin_op, device)
    
    print("==> Evaluation finished.")
