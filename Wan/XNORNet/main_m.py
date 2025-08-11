from __future__ import absolute_import, division, print_function

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
# Assuming data_loaders.py and util.py are in the same directory or accessible
# You'll need to ensure data_loaders.py has a function like build_mnist()
import data_loaders 
import util
from models import nin_m # Assuming models/nin.py is the one from the Canvas

# --- Helper Functions ---
# The save_state function was commented out in your original, 
# saving logic is now directly in the test function.

def train(epoch, model, trainloader, optimizer, criterion, bin_op, device, args):
    """
    Trains the model for one epoch.
    """
    model.train()
    for batch_idx, (data, target) in enumerate(trainloader):
        # Move data and target to the specified device
        data, target = data.to(device), target.to(device)

        # Binarization of weights (if applicable, handled by BinOp)
        bin_op.binarization() 

        optimizer.zero_grad()
        output = model(data)
        
        loss = criterion(output, target)
        loss.backward() # Autograd handles the backward pass

        # Restore full-precision weights before optimizer step (if applicable)
        bin_op.restore()
        # Custom step for BNNs to update gradients for binary weights
        bin_op.updateBinaryGradWeight() 
        
        optimizer.step() # Optimizer updates full-precision weights

        if batch_idx % args.log_interval == 0: # Use args.log_interval
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(trainloader.dataset)} '
                  f'({100. * batch_idx / len(trainloader):.0f}%)]\tLoss: {loss.item():.6f}\t'
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

def test(model, testloader, criterion, bin_op, device, best_acc_global, args):
    """
    Evaluates the model on the test set.
    Saves the model if a new best accuracy is achieved.
    """
    model.eval()
    test_loss = 0
    correct = 0
    
    # Ensure the checkpoint directory exists
    ckpt_dir = os.path.join(args.save_dir, 'ckpt_m') # Use args.save_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Binarize weights for evaluation (if applicable)
    bin_op.binarization() 
    
    with torch.no_grad(): # Disable gradient calculation for testing
        for data, target in testloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item() * data.size(0) # Sum up batch loss, scale by batch size
            pred = output.argmax(dim=1, keepdim=True) # Get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            
    # Restore full-precision weights after evaluation (if applicable)
    bin_op.restore() 
    
    test_loss /= len(testloader.dataset) # Average loss per sample
    
    current_acc = 100. * correct / len(testloader.dataset)

    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(testloader.dataset)} '
          f'({current_acc:.2f}%)')

    if current_acc > best_acc_global[0]:
        print(f'New best accuracy: {current_acc:.2f}%. Saving model...')
        best_acc_global[0] = current_acc
        model_to_save = model.module if isinstance(model, nn.DataParallel) else model
        torch.save({
            'epoch': -1, # Or current epoch if you want to save it
            'state_dict': model_to_save.state_dict(),
            'best_acc': best_acc_global[0],
            'optimizer': None, # Or optimizer.state_dict() if you want to save it
        }, os.path.join(ckpt_dir, args.log + '.pth'))
        print(f'Model saved to {os.path.join(ckpt_dir, args.log + ".pth")}')
        
    print(f'Best Accuracy: {best_acc_global[0]:.2f}%\n')
    return current_acc 


# --- Main Execution ---
if __name__=='__main__':
    parser = argparse.ArgumentParser(description='PyTorch MNIST BNN Training')
    # General arguments
    parser.add_argument('--cpu', action='store_true', help='Disable CUDA and use CPU only')
    parser.add_argument('--seed', type=int, default=1, metavar='S', help='Random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, metavar='N',
                        help='How many batches to wait before logging training status')
    parser.add_argument('--save_dir', type=str, default='.', 
                        help='Directory to save logs and checkpoints (default: current directory)')
    parser.add_argument('--log', default='mnist_bnn_run', type=str,
                        help='Base name for log files and checkpoints (default: mnist_bnn_run)')

    # Data arguments
    parser.add_argument('--batch_size', type=int, default=128, metavar='N',
                        help='Input batch size for training (default: 128)')
    parser.add_argument('--lr_min', type=float, default=0,
                    help='Minimum learning rate for Cosine Annealing (default: 0)')
    parser.add_argument('--test_batch_size', type=int, default=1000, metavar='N',
                        help='Input batch size for testing (default: 1000)')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of data loading workers (default: 2)')
    # Model arguments
    parser.add_argument('--arch', action='store', default='nin', 
                        help='Network architecture: nin (default: nin)')
    parser.add_argument('--flag', type=int, required=True, choices=[0, 1, 2],
                        help='Binary layer configuration: 0 (Net_00: First/Last FP), 1 (Net_01: First FP, Last BP), 2 (Net_11: First/Last BP)')
    parser.add_argument('--pretrained', type=str, default=None, 
                        help='Path to a pretrained model checkpoint (.pth file)')
    
    # Optimizer arguments
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='Initial learning rate (default: 0.01)')
    parser.add_argument('--weight_decay', default=5e-4, type=float, metavar='W',
                        help='Weight decay (L2 penalty) (default: 5e-4)')
    parser.add_argument('--epochs', type=int, default=20, metavar='N',
                        help='Number of epochs to train (default: 300)')

    # Action argument
    parser.add_argument('--evaluate', action='store_true', 
                        help='Evaluate the model on validation set (requires --pretrained)')

    args = parser.parse_args()
    print('==> Options:', args)

    # Set device
    use_cuda = not args.cpu and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"==> Using device: {device}")

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed(args.seed)

    # Prepare data
    print('==> Preparing MNIST data..')
    # IMPORTANT: Ensure you have a build_mnist() function in your data_loaders.py
    # It should return (train_dataset, val_dataset) for MNIST.
    # Example: train_dataset, val_dataset = data_loaders.build_mnist(data_augmentation=False)
    # For MNIST, data augmentation is typically minimal (e.g., normalization).
    try:
        # Assuming build_mnist takes a data_dir argument or has a default
        # Also assuming standard MNIST normalization.
        train_dataset, val_dataset = data_loaders.build_mnist() 
    except AttributeError:
        print("ERROR: `data_loaders.build_mnist()` not found. Please implement it.")
        print("It should return train_dataset and val_dataset for MNIST.")
        exit(1)
    except Exception as e:
        print(f"Error loading MNIST data: {e}")
        exit(1)
        
    trainloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=use_cuda
    )
    testloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=use_cuda
    )

    # Define model
    print(f'==> Building model {args.arch} with flag {args.flag} for MNIST (1 input channel, 10 classes)...')
    # The models from your nin.py (adapted for MNIST) expect input_channels and num_classes
    num_classes = 10
    input_channels = 1 

    if args.arch == 'nin':
        if args.flag == 0:
            model = nin_m.Net_00(num_classes=num_classes, input_channels=input_channels)
        elif args.flag == 1:
            model = nin_m.Net_01(num_classes=num_classes, input_channels=input_channels)
        elif args.flag == 2:
            model = nin_m.Net_11(num_classes=num_classes, input_channels=input_channels)
        else: # Should be caught by argparse choices, but as a safeguard
            raise ValueError(f"Invalid flag for model type: {args.flag}. Must be 0, 1, or 2.")
    else:
        raise Exception(f'{args.arch} is currently not supported')

    model.to(device)
    
    best_acc_container = [0.0]  # Use a list to pass best_acc by reference-like behavior

    if args.pretrained:
        print(f'==> Loading pretrained model from {args.pretrained} ...')
        if os.path.isfile(args.pretrained):
            checkpoint = torch.load(args.pretrained, map_location=device)
            
            # Handle DataParallel-saved models
            state_dict = checkpoint.get('state_dict', checkpoint) # Allow for raw state_dict or checkpoint dict
            
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            is_model_currently_dp = isinstance(model, nn.DataParallel)
            
            # Check if the saved model was DataParallel by looking for 'module.' prefix
            saved_model_was_dp = any(k.startswith('module.') for k in state_dict.keys())

            for k, v in state_dict.items():
                name = k
                if saved_model_was_dp and not is_model_currently_dp:
                    if k.startswith('module.'):
                        name = k[7:] # remove `module.`
                elif not saved_model_was_dp and is_model_currently_dp:
                     # This case implies loading a non-DP model into a DP wrapper.
                     # The wrapper will handle it, or you might need to prefix with 'module.'
                     # However, it's generally better to load_state_dict before wrapping with DP.
                     # For simplicity, we assume if current is DP, it will manage.
                     pass
                new_state_dict[name] = v
            
            try:
                model.load_state_dict(new_state_dict, strict=True) # Try strict loading first
                best_acc_container[0] = checkpoint.get('best_acc', 0.0)
                print(f"Pretrained model loaded. Best accuracy from checkpoint: {best_acc_container[0]:.2f}%")
            except RuntimeError as e:
                print(f"Warning: Error loading state_dict strictly: {e}. Trying non-strict.")
                model.load_state_dict(new_state_dict, strict=False)
                best_acc_container[0] = checkpoint.get('best_acc', 0.0) # Still try to get best_acc
                print(f"Pretrained model loaded non-strictly. Best accuracy from checkpoint: {best_acc_container[0]:.2f}%")

        else:
            print(f"Error: Pretrained model file not found at {args.pretrained}. Starting from scratch.")
            best_acc_container[0] = 0.0
    else:
        print('==> Initializing model parameters ...')
        best_acc_container[0] = 0.0
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                # Batch norm weights are often initialized to 1, biases to 0
                # This is already handled in your BinConv2d for its BN layers.
                # For FP BN layers (like in Net_00 start/end):
                if m.weight is not None:
                    m.weight.data.fill_(1.0)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear): # If any linear layers were added
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    m.bias.data.zero_()

    if use_cuda and torch.cuda.device_count() > 1 and not args.evaluate:
        print(f"==> Using {torch.cuda.device_count()} GPUs for DataParallel training.")
        model = nn.DataParallel(model)
    
    # print(model) # Optionally print model structure

    # Define optimizer and criterion
    # Using Adam as in your original script
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss().to(device) # Ensure criterion is also on device
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)

    # Define the binarization operator
    print("==> Setting up Binarization Operator (from util.BinOp)...")
    try:
        # Ensure util.BinOp is correctly defined and compatible with your model and BNN strategy.
        # It typically handles which layers' weights to binarize, how to store FP weights, etc.
        bin_op = util.BinOp(model) 
        print("BinOp initialized successfully.")
    except Exception as e:
        print(f"Critical Error: Failed to initialize BinOp from util.py: {e}")
        print("Please ensure 'util.py' and the 'BinOp' class are correctly defined and compatible with the model.")
        exit(1)

    if args.evaluate:
        print("==> Starting evaluation...")
        if not args.pretrained:
            print("Warning: Evaluating an uninitialized model (no --pretrained path was given). Accuracy will likely be random.")
        test(model, testloader, criterion, bin_op, device, best_acc_container, args)
        exit(0)

    print("==> Starting training...")
    acc_list = []
    ckpt_dir = os.path.join(args.save_dir, 'ckpt_m') # Ensure directory exists
    os.makedirs(ckpt_dir, exist_ok=True)
    # log_dir = os.path.join(args.save_dir, 'logs') # For accuracy log
    # os.makedirs(log_dir, exist_ok=True)


    for epoch in range(1, args.epochs + 1):
        train(epoch, model, trainloader, optimizer, criterion, bin_op, device, args)
        acc = test(model, testloader, criterion, bin_op, device, best_acc_container, args)
        acc_list.append(acc)
        scheduler.step()
    
    print(f"==> Training finished. Best Test Accuracy: {best_acc_container[0]:.2f}%")
        
    acc_log_path = os.path.join(ckpt_dir, args.log + '_test_acc.txt')
    try:
        with open(acc_log_path, 'w') as test_log_file:
            test_log_file.write(str(acc_list))
        print(f"Accuracy log saved to {acc_log_path}")
    except IOError as e:
        print(f"Error writing accuracy log to {acc_log_path}: {e}")

    print("Run complete.")
