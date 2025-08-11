# python nin_test_noise.py --ckpt bin01_0 --flag 1 --noise_std 0.1

from __future__ import absolute_import, division, print_function

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import data_loaders
import util
from models import nin
import random
from torchsummary import summary
import numpy as np

def print_model_statistics(model):
    """
    Prints Min, Max, Mean, and Median for each parameter in the model.
    """
    print("\n==> Model Parameter Statistics (before any runtime binarization):")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"  Layer: {name} (Shape: {param.shape})")

def calculate_and_print_sparsity(model):
    """
    計算並打印每個 BinConv2d 層的權重稀疏度。
    稀疏度定義為被二值化為 +1 的權重百分比。
    """
    print("\n==> Calculating Sparsity of BinConv2d Layers...")
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, nin.BinConv2d):
                weights = module.conv.weight.data
                total_weights = weights.nelement()
                if total_weights == 0:
                    continue
                positive_weights = (weights > 0).sum().item()
                sparsity = 100. * positive_weights / total_weights
                print(f"  Layer: {name} (Type: BinConv2d)")
                print(f"    Sparsity (+1's percentage): {sparsity:.2f}% ({positive_weights}/{total_weights})")

def add_gaussian_noise_to_weights(model, std_dev):
    """
    對 BinConv2d 層的權重添加高斯噪聲。
    此函數應在權重二值化後調用。
    """
    # print(f"\n==> Adding Gaussian Noise (std_dev = {std_dev}) to BinConv2d weights...")
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, nin.BinConv2d):
                weights = module.conv.weight.data
                # 生成與權重形狀相同、均值為0、標準差為1的噪聲，然後乘以std_dev
                noise = torch.randn_like(weights) * std_dev
                # 將噪聲添加到權重上 (in-place operation)
                weights.add_(noise)
                # print(f"  Noise added to layer: {name}")

def evaluate(model, testloader, criterion, bin_op, device, noise_std=0.0):
    """
    在測試數據集上評估給定的模型。
    """
    model.eval()
    test_loss = 0
    correct = 0
    total_samples = 0

    # 為評估二值化權重
    if bin_op:
        # print("==> Binarizing weights for evaluation...")
        bin_op.binarization()

        # [新增] 如果 noise_std > 0，則對二值化後的權重添加高斯噪聲
        if noise_std > 0:
            add_gaussian_noise_to_weights(model, noise_std)
        
        # 稀疏度計算現在會反映加噪聲前的情況
        # calculate_and_print_sparsity(model)
    
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(testloader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            loss = criterion(output, target)
            test_loss += loss.item() * data.size(0)

            pred = output.argmax(dim=1, keepdim=True) 
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_samples += data.size(0)

            # if batch_idx % 50 == 0:
                # print(f"  Batch {batch_idx}/{len(testloader)}")
            
    if bin_op:
        # print("==> Restoring full-precision weights...")
        bin_op.restore() 
    
    avg_loss = test_loss / total_samples
    accuracy = 100. * correct / total_samples

    # print(f'\nTest Set Results (with noise_std = {noise_std}):')
    # print(f'  Average loss: {avg_loss:.4f}')
    # print(f'  Accuracy: {correct}/{total_samples} ({accuracy:.2f}%)')
    
    return accuracy, avg_loss

# --- Main Execution ---
if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Binary Neural Network Evaluation Script')
    parser.add_argument('--ckpt', type=str, required=True, help='Checkpoint name')
    parser.add_argument('--ckpt_dir', type=str, default="ckpt", help='Checkpoint directory')
    parser.add_argument('--arch', type=str, default='nin', help='Network architecture')
    parser.add_argument('--flag', type=int, required=True, default=None, help='Flag for nin.Net model variant')
    
    # 新增命令列參數來控制噪聲標準差
    parser.add_argument('--noise_std', type=float, default=0.0,
                        help='Standard deviation of Gaussian noise to add to binarized weights. Default: 0.0 (no noise).')
                        
    parser.add_argument('--cpu', action='store_true', help='Set if only CPU is available')
    parser.add_argument('--batch_size', type=int, default=100, help='Input batch size for testing')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of data loading workers')
    parser.add_argument('--summary', action='store_true', help='whether use torch summary')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')

    args = parser.parse_args()
    print('==> Evaluation Options:', args)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"==> Using device: {device}")

    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(args.seed)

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
            exit(1)
    else:
        raise Exception(f'{args.arch} is currently not supported')

    checkpoint_path = os.path.join(args.ckpt_dir, args.ckpt + '.pth')
    if os.path.isfile(checkpoint_path):
        print(f'==> Loading checkpoint from {checkpoint_path} ...')
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            state_dict = checkpoint.get('state_dict', checkpoint)
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k
                new_state_dict[name] = v
            model.load_state_dict(new_state_dict)
            print("Checkpoint loaded successfully.")
            if 'best_acc' in checkpoint:
                 print(f"  Checkpoint's best accuracy (during its training): {checkpoint['best_acc']:.2f}%")
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            exit(1)
    else:
        print(f"Error: Checkpoint file not found at {checkpoint_path}")
        exit(1)

    model.to(device)
    # print_model_statistics(model) # Can be disabled for cleaner output
    criterion = nn.CrossEntropyLoss()

    bin_op = None
    try:
        if any(isinstance(m, nin.BinConv2d) for m in model.modules()):
            print("==> Model contains binarized layers, setting up Binarization Operator...")
            bin_op = util.BinOp(model)
            print("BinOp initialized.")
        else:
            print("==> Model does not appear to use BinConv2d layers requiring BinOp.")
    except Exception as e:
        print(f"Error initializing BinOp: {e}")

    if args.summary:
        print("\n==> Model Summary (using torchsummary):")
        summary(model, input_size=(3, 32, 32), device=device.type)
    
    model0 = model
        
    print("==> Starting evaluation...")
    # 將 noise_std 參數傳遞給 evaluate 函數
    
    # 3. 遍歷所有標準差值，並調用評估函數
    accuracies = []
    losses = []
    accuracy0, loss0 = evaluate(model, testloader, criterion, bin_op, device, 0)
    # accuracies.append(accuracy)
    # losses.append(loss)
    
    num_steps = 25
    std_values = np.linspace(0.001, 0.22, num_steps)
    
    for std in std_values:
        model = model0
        accuracy, loss = evaluate(model, testloader, criterion, bin_op, device, std)
        accuracies.append(accuracy)
        losses.append(loss)

    # 4. (可選) 輸出最終結果，方便您複製貼上
    print("\n\n=== Summary of Accuracies vs. Noise Std ===")
    # for std, acc in zip(std_values, accuracies):
    #     print(f"Std: {std:.4f}, Accuracy: {acc:.2f}%")
    print("std_var:")
    print('0')
    for std, acc, los in zip(std_values, accuracies, losses):
        print(f"{std:.4f}")
    print("\nacc:") 
    print(f"{accuracy0:.2f}")
    for std, acc, los in zip(std_values, accuracies, losses):
        print(f"{acc:.2f}")
    print('\nloss:')
    print(f"{loss0:.6f}")
    for std, acc, los in zip(std_values, accuracies, losses):
        print(f"{los:.6f}")
    
    print("==> Evaluation finished.")