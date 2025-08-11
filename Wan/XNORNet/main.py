from __future__ import absolute_import, division, print_function

import argparse
import os
# It's good practice to handle device selection more centrally
# device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

import torch
import torch.nn as nn
import torch.optim as optim
# Assuming data_loaders.py and util.py are in the same directory or accessible
import data_loaders
import util
from models import nin # Assuming models/nin.py exists and defines Net


# --- Helper Functions ---
# def save_state(model, best_acc, filename=os.path.join('ckpt', args.log + '_trainloss.txt')):
#     print('==> Saving model ...')
#     # Ensure the directory exists
#     os.makedirs(os.path.dirname(filename), exist_ok=True)
 
#         # Save module state_dict if it's from DataParallel, otherwise just state_dict
#     # The aformentioned key replacement is implicitly handled if you save model.module.state_dict()
#     torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), filename)

def train(epoch, model, trainloader, optimizer, criterion, bin_op, device):
    model.train()
    for batch_idx, (data, target) in enumerate(trainloader):
        # Binarization of weights happens here
        bin_op.binarization() # This likely modifies weights in-place

        data, target = data.to(device), target.to(device) # Removed Variable, use .to(device)
        optimizer.zero_grad()
        output = model(data)
        
        loss = criterion(output, target)
        loss.backward() # Autograd handles the backward pass

        # Restore full-precision weights before optimizer step if that's the intended BNN logic
        bin_op.restore()
        # This custom step is crucial for BNNs; it accumulates/updates gradients for binary weights
        bin_op.updateBinaryGradWeight() 
        
        optimizer.step() # Optimizer updates full-precision weights using custom gradients

        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(trainloader.dataset)} '
                  f'({100. * batch_idx / len(trainloader):.0f}%)]\tLoss: {loss.item():.6f}\t'
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

def test(model, testloader, criterion, bin_op, device, best_acc_global):
    model.eval()
    test_loss = 0
    correct = 0
    
    # Binarize weights for evaluation
    bin_op.binarization() 
    
    with torch.no_grad(): # Disable gradient calculation for testing
        for data, target in testloader:
            data, target = data.to(device), target.to(device) # Use .to(device)
            output = model(data)
            test_loss += criterion(output, target).item() # Sum up batch loss
            pred = output.argmax(dim=1, keepdim=True) # Get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            
    # Restore full-precision weights after evaluation
    bin_op.restore() 
    
    test_loss /= len(testloader) # Average loss over batches
    # The original code's test_loss was scaled by batch_size later, 
    # it's more standard to average loss per sample or per batch.
    # test_loss /= len(testloader.dataset) # Average loss per sample
    
    current_acc = 100. * correct / len(testloader.dataset)

    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(testloader.dataset)} '
          f'({current_acc:.2f}%)')

    if current_acc > best_acc_global[0]: # Use a list or mutable object to modify global-like best_acc
        best_acc_global[0] = current_acc
        torch.save(model.module.state_dict(), os.path.join('ckpt', args.log + '.pth'))
        # save_state(model, best_acc_global[0]) # Save the potentially DataParallel model correctly
        print(f'New best accuracy: {best_acc_global[0]:.2f}% saved.')
        
    print(f'Best Accuracy: {best_acc_global[0]:.2f}%\n')
    return current_acc 


def adjust_learning_rate(optimizer, epoch, update_list=[120, 200, 240, 280], factor=0.1):
    if epoch in update_list:
        print(f"Adjusting learning rate at epoch {epoch}")
        for param_group in optimizer.param_groups:
            param_group['lr'] *= factor


# --- Main Execution ---
if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', action='store_true', help='Set if only CPU is available')
    parser.add_argument('--arch', action='store', default='nin', help='Network architecture: nin')
    parser.add_argument('--lr', type=float, default=0.01, help='Initial learning rate')
    parser.add_argument('--pretrained', type=str, default=None, help='Path to pretrained model')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate the model')
    # Added some common arguments
    parser.add_argument('--batch_size', type=int, default=128, help='Input batch size for training')
    parser.add_argument('--test_batch_size', type=int, default=100, help='Input batch size for testing')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs to train')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--flag', type=int, required=True, default=None, help='Type for binary layer. 0 for original, 1 for last, 2 for first and last')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of data loading workers')
    parser.add_argument('--weight_decay',
                    default=5e-4,
                    type=float,
                    metavar='W',
                    help='weight decay (default: 5e-4)')
    parser.add_argument('--log',
                    default=None,
                    type=str,
                    help='the location for log')

    args = parser.parse_args()
    print('==> Options:', args)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"==> Using device: {device}")


    # Set seed
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(args.seed)

    # Prepare data
    print('==> Preparing data..')
    # Using data_loaders.build_cifar() as in the original snippet
    train_dataset, val_dataset = data_loaders.build_cifar() # Ensure this function is correct
    trainloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True if device.type == 'cuda' else False
    )
    testloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True if device.type == 'cuda' else False
    )

    # Define model
    print(f'==> Building model {args.arch}...')
    if args.arch == 'nin':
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
    else:
        raise Exception(f'{args.arch} is currently not supported')

    best_acc_container = [0.0]  # Use a list to pass best_acc by reference-like behavior

    if args.pretrained:
        print(f'==> Loading pretrained model from {args.pretrained} ...')
        try:
            # Ensure map_location for loading if training on GPU but loading on CPU or vice-versa
            pretrained_model = torch.load(args.pretrained, map_location=device)
            best_acc_container[0] = pretrained_model.get('best_acc', 0.0) # Use .get for safety
            
            # Handle DataParallel-saved models
            state_dict = pretrained_model['state_dict']
            # If current model is not DataParallel but saved one was, strip 'module.'
            # If current model IS DataParallel but saved one was not, might need to add 'module.' (less common for saving)
            # Simplest: load to a non-DataParallel model first, then wrap if needed.
            # Or, smarter loading:
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            is_model_data_parallel = isinstance(model, nn.DataParallel)
            
            for k, v in state_dict.items():
                name = k
                if k.startswith('module.') and not is_model_data_parallel:
                    name = k[7:] # remove `module.`
                elif not k.startswith('module.') and is_model_data_parallel:
                    # This case is less common as usually module.state_dict is saved
                    # name = 'module.' + k 
                    pass # Assume saved state_dict is fine or already from module
                new_state_dict[name] = v
            model.load_state_dict(new_state_dict)
            print(f"Pretrained model loaded. Best accuracy: {best_acc_container[0]:.2f}%")
        except FileNotFoundError:
            print(f"Error: Pretrained model not found at {args.pretrained}. Starting from scratch.")
            best_acc_container[0] = 0.0
        except Exception as e:
            print(f"Error loading pretrained model: {e}. Starting from scratch.")
            best_acc_container[0] = 0.0

    else:
        print('==> Initializing model parameters ...')
        best_acc_container[0] = 0.0
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming He initialization is generally preferred over small normal for ReLUs
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # m.weight.data.normal_(0, 0.05) # Original initialization
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear): # Also good to initialize linear layers
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    m.bias.data.zero_()


    model.to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1 and not args.evaluate: # Only DataParallel for training if multiple GPUs
        print(f"==> Using {torch.cuda.device_count()} GPUs for DataParallel training.")
        model = nn.DataParallel(model)
    
    # print(model)


    # Define optimizer and criterion
    # The original param_dict logic is fine, but can be simplified if all params share same LR/decay
    # For BNNs, specific layers (like the first or last) might use different learning rates or not be binarized.
    # Assuming all params are handled similarly for now.
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5) # Original had 1e-5
    criterion = nn.CrossEntropyLoss()

    # Define the binarization operator
    # This is crucial and its implementation in util.py will dictate much of the BNN behavior
    print("==> Setting up Binarization Operator...")
    try:
        bin_op = util.BinOp(model) # Ensure util.BinOp is correctly defined
        print("BinOp initialized.")
    except Exception as e:
        print(f"Error initializing BinOp: {e}")
        print("Please ensure 'util.py' and the 'BinOp' class are correctly defined and compatible.")
        exit()


    if args.evaluate:
        print("==> Starting evaluation...")
        if not args.pretrained:
            print("Warning: Evaluating an uninitialized model (no --pretrained path given).")
        test(model, testloader, criterion, bin_op, device, best_acc_container)
        exit(0)

    print("==> Starting training...")
    acc_list = []
    for epoch in range(1, args.epochs + 1):
        adjust_learning_rate(optimizer, epoch) # Original update_list: [120, 200, 240, 280]
        train(epoch, model, trainloader, optimizer, criterion, bin_op, device)
        acc = test(model, testloader, criterion, bin_op, device, best_acc_container)
        acc_list.append(acc)
    
    print(f"==> Training finished. Best Test Accuracy: {best_acc_container[0]:.2f}%")
        
        
    with open(os.path.join('ckpt', args.log +'test_acc.txt'), 'w') as test_log:
        test_log.write(str(acc_list))
        test_log.write('\n')
        test_log.write(str(best_acc_container[0]))
        test_log.write('\n')
        test_log.write(str(args))
    print("Complete")
