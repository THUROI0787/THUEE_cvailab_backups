import argparse
import os
import torch
import torch.nn as nn
import torch.optim
from models.resnet_models import resnet19
import data_loaders
from functions import seed_all, get_logger
from models.spikingtempbalance import Tempbalance

# ==================== 环境配置 ====================
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3,4,5"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 参数配置 ====================
def get_args():
    parser = argparse.ArgumentParser(description='SNN Training with TempBalance')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--lr', type=float, default=0.1, help='base learning rate')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--T', type=int, default=2, help='snn time steps')
    parser.add_argument('--momentum', type=float, default=0.8, help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=1000)
    
    # TempBalance 专用参数
    parser.add_argument('--lr_min_ratio', type=float, default=0.3)
    parser.add_argument('--lr_max_ratio', type=float, default=1.5)
    parser.add_argument('--phase1_epochs', type=int, default=50, 
                      help='禁用TempBalance的预热epoch数')
    parser.add_argument('--conv_norm', type=float, default=0.3, 
                      help='卷积层归一化系数')
    parser.add_argument('--time_reduce', type=str, default='mean', 
                      choices=['mean', 'flatten'], help='时间维度处理方式')
    
    # 日志和保存
    parser.add_argument('--log', type=str, default='debug')
    # parser.add_argument('--save_dir', type=str, default='ckpt')
    
    return parser.parse_args()

# ==================== 模型 & 数据 ====================
def build_snn_model(args):
    model = resnet19(num_classes=10)
    model.T = args.T  # 设置时间步长
    
    # 注册脉冲监控钩子
    for name, m in model.named_modules():
        if hasattr(m, 'register_spike_hook'):
            m.register_buffer('spike_rate', torch.zeros(1))
            def hook(module, input, output):
                module.spike_rate.fill_(output.mean().item())
            m.register_forward_hook(hook)
    
    return model

def get_data_loaders(args):
    train_set, val_set = data_loaders.build_cifar()
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, 
        num_workers=4, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        val_set, batch_size=args.batch_size, 
        shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, test_loader

# ==================== 训练逻辑 ====================
def train_epoch(model, loader, criterion, optimizer, epoch, phase):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        
        # SNN前向传播 [B,T,C,H,W]
        outputs = model(inputs)
        loss = criterion(outputs.mean(1), targets)  # 时间维度平均
        
        loss.backward()
        
        # 阶段3的梯度裁剪
        if phase == 3:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
        optimizer.step()
        
        # 统计信息
        running_loss += loss.item()
        _, predicted = outputs.mean(1).cpu().max(1)
        total += targets.size(0)
        correct += predicted.eq(targets.cpu()).sum().item()
    
    return running_loss / len(loader), 100 * correct / total

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        outputs = model(inputs).mean(1)  # 时间维度平均
        _, predicted = outputs.cpu().max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    return 100 * correct / total

# ==================== 主流程 ====================
def main():
    args = get_args()
    seed_all(args.seed)
    
    # # 创建目录
    # os.makedirs(args.log_dir, exist_ok=True)
    # os.makedirs(args.save_dir, exist_ok=True)
    
    # 初始化模型和数据
    model = build_snn_model(args)
    # checkpoint = torch.load('/home/zhaory/TET/ckpt/SDG_tempbalance.pth', map_location=device)
    # model.load_state_dict(checkpoint)
    # print(f"Loaded weights from {checkpoint_path}")
        
    parallel_model = torch.nn.DataParallel(model).to(device)
    train_loader, test_loader = get_data_loaders(args)
    criterion = nn.CrossEntropyLoss().to(device)
    
    # ===== 1. 初始化TempBalance =====
    tb_scheduler = Tempbalance(
        net=model,
        lr_min_ratio=args.lr_min_ratio,
        lr_max_ratio=args.lr_max_ratio,
        conv_norm=args.conv_norm,
        pl_fitting='fix-finger',
        time_reduce=args.time_reduce,
        remove_first_layer=True,
        remove_last_layer=True
    )
    
    # ===== 2. 构建优化器 =====
    opt_params_groups, _ = tb_scheduler.build_optimizer_param_group(args.lr)
    optimizer = torch.optim.SGD(
        opt_params_groups,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True
    )
    
    # ===== 3. 学习率调度 =====
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs - args.phase1_epochs,
        eta_min=0.01 * args.lr
    )
    
    # ===== 4. 训练循环 =====
    logger = get_logger(os.path.join('ckpt', args.log + '.log'))
    logger.info(f"Start training with args: {vars(args)}")
    best_acc = 0.0
    
        
    for epoch in range(args.epochs):
        # === 阶段判断 ===
        if epoch < args.phase1_epochs:
            phase = 1  # 预热阶段：禁用TempBalance
            # for pg in optimizer.param_groups:
            #     pg['lr'] = args.lr
            scheduler.step()
            tb_scheduler.print_layer_alphas()
            
        # elif epoch < args.epochs * 0.8:
        #     phase = 2  # 主训练阶段：启用TempBalance
        #     current_lr = scheduler.get_last_lr()[0]
        #     tb_scheduler.step(optimizer, current_lr)
            
        #     for pg in optimizer.param_groups:
        #         name = pg['name'].lower()
        #         if 'conv' in name and 'downsample' not in name:  # conv: >= 0.6*lr
        #             pg['lr'] = max(pg['lr'], 0.6 * current_lr)
        #         elif 'fc' in name or 'linear' in name:  # fc: <=1.3*lr
        #             pg['lr'] = min(pg['lr'], 1.3 * current_lr)
            
        #     scheduler.step()
        else:
            phase = 3  # 微调阶段：冻结TempBalance
            for pg in optimizer.param_groups:
                pg['lr'] *= 0.99  # 线性衰减
        
        # === 训练/验证 ===
        train_loss, train_acc = train_epoch(parallel_model, train_loader, criterion, optimizer, epoch, phase)
        test_acc = evaluate(parallel_model, test_loader)
        
        # === 日志记录 ===
        spike_rates = [m.spike_rate.item() for m in model.modules() if hasattr(m, 'spike_rate')]
        lrs = [pg['lr'] for pg in optimizer.param_groups[:3]]  # 记录前3层学习率
        
        logger.info(
            f"Epoch {epoch}/{args.epochs} [Phase {phase}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Test Acc: {test_acc:.2f}% | LRs: {[f'{lr:.3e}' for lr in lrs]} | " )
            # f"Spike Rates: {[f'{r:.3f}' for r in spike_rates[:3]]}..."
        
        # === 模型保存 ===
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                parallel_model.module.state_dict(),
                os.path.join('ckpt', f'SDG_benchmark.pth')
            )
            logger.info(f"New best accuracy: {best_acc:.2f}%, model saved.")
    
    logger.info(f"Training completed. Best test accuracy: {best_acc:.2f}%")

if __name__ == '__main__':
    main()