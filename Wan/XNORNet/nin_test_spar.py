# python nin_test_spar.py --ckpt bin01_0 --flag 1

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

def calculate_and_print_sparsity(model):
    """
    計算並打印每個 BinConv2d 層的權重稀疏度。
    稀疏度定義為被二值化為 +1 的權重百分比。
    此函數應在模型權重被二值化後調用。
    """
    print("\n==> Calculating Sparsity of BinConv2d Layers...")
    with torch.no_grad():
        # 遍歷命名模塊以獲取層的名稱
        for name, module in model.named_modules():
            # 檢查模塊是否為 nin.py 中特定的二值化卷積層
            if isinstance(module, nin.BinConv2d):
                # 訪問 BinConv2d 模塊內 nn.Conv2d 層的權重張量
                weights = module.conv.weight.data
                
                total_weights = weights.nelement()
                if total_weights == 0:
                    continue
                
                # 計算等於 +1 的權重數量。
                # .sign() 將值二值化為 -1, 0, 1。我們假設 0 的影響可以忽略不計，
                # 我們關心的是二值化後的正值部分。
                positive_weights = (weights > 0).sum().item()
                
                # 計算稀疏度為 +1 的比例
                sparsity = 100. * positive_weights / total_weights
                
                print(f"  Layer: {name} (Type: BinConv2d)")
                print(f"    Sparsity (+1's percentage): {sparsity:.2f}% ({positive_weights}/{total_weights})")
    
def evaluate(model, testloader, criterion, bin_op, device):
    """
    在測試數據集上評估給定的模型。
    """
    model.eval()
    test_loss = 0
    correct = 0
    total_samples = 0

    # 為評估二值化權重
    if bin_op:
        print("==> Binarizing weights for evaluation...")
        bin_op.binarization()
        
        # 新增：在二值化後計算並打印稀疏度
        calculate_and_print_sparsity(model)
        # print_model_statistics(model)
    
    with torch.no_grad(): # 禁用梯度計算以進行測試
        for batch_idx, (data, target) in enumerate(testloader):
            # print(data.shape)
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            loss = criterion(output, target)
            test_loss += loss.item() * data.size(0) # 累計總損失

            pred = output.argmax(dim=1, keepdim=True) 
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_samples += data.size(0)

            if batch_idx % 50 == 0:
                print(f"  Batch {batch_idx}/{len(testloader)}")
            
    # 評估後恢復全精度權重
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

    # 設置設備
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"==> Using device: {device}")

    # 設置隨機種子以保證可重複性
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(args.seed)

    # 準備數據
    print('==> Preparing data...')
    try:
        # 假設 build_cifar 返回 (train_dataset, val_dataset)
        # 我們只需要 val_dataset 進行測試
        _, val_dataset = data_loaders.build_cifar() 
        if val_dataset is None:
            raise ValueError("Validation dataset not loaded properly by data_loaders.build_cifar()")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure 'data_loaders.py' and its 'build_cifar' function are correct.")
        exit(1)
        
    testloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, # 測試時 shuffle 應為 False
        num_workers=args.num_workers, pin_memory=True if device.type == 'cuda' else False
    )
    print(f"Test data loaded: {len(val_dataset)} samples.")

    # 定義模型
    print(f'==> Building model {args.arch}...')
    if args.arch == 'nin':
        # 重要：這假設您在 models/nin.py 中的 nin.Net 類別
        # 能正確接受一個可選的 'flag' 參數。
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

    # 加載預訓練模型
    checkpoint_path = os.path.join(args.ckpt_dir, args.ckpt + '.pth')
    if os.path.isfile(checkpoint_path):
        print(f'==> Loading checkpoint from {checkpoint_path} ...')
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # 處理來自 DataParallel 或單 GPU 的 state_dict
            state_dict = checkpoint.get('state_dict', checkpoint) # 檢查 'state_dict' 鍵是否存在

            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k # 移除 `module.` 前綴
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
    # 定義損失函數
    criterion = nn.CrossEntropyLoss()

    # 定義二值化操作符
    bin_op = None
    try:
        # 檢查模型是否使用需要 BinOp 的二值化
        if any(isinstance(m, nin.BinConv2d) for m in model.modules()): # 假設 BinConv2d 是二值化層的類型
            print("==> Model contains binarized layers, setting up Binarization Operator...")
            bin_op = util.BinOp(model) # 確保 util.BinOp 已正確定義
            print("BinOp initialized.")
        else:
            print("==> Model does not appear to use BinConv2d layers requiring BinOp for this test script's eval logic.")
    except AttributeError: # 如果 nin.BinConv2d 不存在
        print("Warning: nin.BinConv2d not found. Assuming no special binarization op needed for test or util.BinOp handles it.")
    except Exception as e:
        print(f"Error initializing BinOp: {e}")
        print("If your model is a BNN, ensure 'util.py' and 'BinOp' class are correct.")

    # 開始評估
    if args.summary:
        print("\n==> Model Summary (using torchsummary):")
        summary(model, input_size=(3, 32, 32), device=device.type)
        
    print("==> Starting evaluation...")
    evaluate(model, testloader, criterion, bin_op, device)
    
    print("==> Evaluation finished.")