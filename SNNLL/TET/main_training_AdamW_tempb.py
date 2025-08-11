import argparse
import shutil
import os
import time
import torch
import warnings
import torch.nn as nn
import torch.nn.parallel
import torch.optim
from models.VGG_models import *
from models.resnet_models import *
# from models.resnet import *
import data_loaders
from functions import TET_loss, seed_all, get_logger
from models.tempbalance import Tempbalance

os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3,4,5"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='PyTorch Temporal Efficient Training')
parser.add_argument('-j',
                    '--workers',
                    default=8,
                    type=int,
                    metavar='N',
                    help='number of data loading workers (default: 10)')
parser.add_argument('--epochs',
                    default=150,
                    type=int,
                    metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start_epoch',
                    default=0,
                    type=int,
                    metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b',
                    '--batch_size',
                    default=128,
                    type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--lr',
                    '--learning_rate',
                    default=0.001,
                    type=float,
                    metavar='LR',
                    help='initial learning rate',
                    dest='lr')
parser.add_argument('--seed',
                    default=1000,
                    type=int,
                    help='seed for initializing training. ')
parser.add_argument('--T',
                    default=2,
                    type=int,
                    metavar='N',
                    help='snn simulation time (default: 2)')
parser.add_argument('--means',
                    default=1.0,
                    type=float,
                    metavar='N',
                    help='make all the potential increment around the means (default: 1.0)')
parser.add_argument('--TET',
                    action='store_true',
                    default=False,
                    help='use Temporal Efficient Training (default: False)')
parser.add_argument('--lamb',
                    default=0.05,
                    type=float,
                    metavar='N',
                    help='adjust the norm factor to avoid outlier (default: 0.0)')
parser.add_argument('--log',
                    default=None,  # !! change for debugging
                    type=str,
                    help='the location for log')
parser.add_argument('--conv_wd', default=3e-4, type=float, help='weight decay for conv layers')
parser.add_argument('--fc_wd', default=1e-5, type=float, help='weight decay for fc layers')
parser.add_argument('--warmup_epochs', default=5, type=int, help='epochs to disable tempbalance')
args = parser.parse_args()


def train(model, device, train_loader, criterion, optimizer, epoch, args):
    running_loss = 0
    # start_time = time.time()
    model.train()
    M = len(train_loader)
    total = 0
    correct = 0
    for i, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        labels = labels.to(device)
        images = images.to(device)
        outputs = model(images)
        mean_out = outputs.mean(1)  # ! change for SNN
        # args.TET = 1  # ! change for debugging 
        if args.TET:
            loss = TET_loss(outputs,labels,criterion,args.means,args.lamb)
        else:
            loss = criterion(mean_out,labels)  # ! mean_out for SNN
        running_loss += loss.item()
        loss.mean().backward()
        optimizer.step()
        total += float(labels.size(0))
        _, predicted = mean_out.cpu().max(1)  # ! change for SNN 
        correct += float(predicted.eq(labels.cpu()).sum().item())
    return running_loss, 100 * correct / total

@torch.no_grad()
def test(model, test_loader, device):
    correct = 0
    total = 0
    model.eval()
    for batch_idx, (inputs, targets) in enumerate(test_loader):
        inputs = inputs.to(device)
        outputs = model(inputs)  # [B, T, 10]
        mean_out = outputs.mean(1)  # [B, 10]  # ! change for SNN
        _, predicted = mean_out.cpu().max(1)  # [values, indices]  # !!!
        total += float(targets.size(0))
        correct += float(predicted.eq(targets).sum().item())
        if batch_idx % 100 == 0:
            acc = 100. * float(correct) / float(total)
            print(batch_idx, len(test_loader), ' Acc: %.5f' % acc)
    final_acc = 100 * correct / total
    return final_acc


if __name__ == '__main__':
    seed_all(args.seed)
    train_dataset, val_dataset = data_loaders.build_cifar()
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, 
                                             shuffle=True, num_workers=args.workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size,
                                            shuffle=False, num_workers=args.workers, pin_memory=True)

    model = resnet19(num_classes=10)
    model.T = args.T
    parallel_model = torch.nn.DataParallel(model).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    
    # 1. 初始化Tempbalance (添加ESD打印选项用于调试)
    tb_scheduler = Tempbalance(
        net=model,
        lr_min_ratio=0.5,
        lr_max_ratio=1.3,
        pl_fitting='median',  # 更稳定的拟合方式
        filter_zeros=True    # 过滤小特征值
    )
    
    # 2. 获取参数组并设置分层weight decay
    opt_params_groups, layer_count = tb_scheduler.build_optimizer_param_group(untuned_lr=args.lr)
    print(opt_params_groups)
    # print(layer_count)
    
    # 分层设置weight decay（安全版本）
    for param_group in opt_params_groups:
        # 跳过未调优的参数组（最后一个组）
        if 'name' not in param_group:
            param_group['weight_decay'] = args.weight_decay  # 使用全局weight decay
            continue
        
        name = param_group['name'].lower()
        if 'conv' in name:
            param_group['weight_decay'] = args.conv_wd  # 卷积层较强正则
        elif 'fc' in name or 'linear' in name:
            param_group['weight_decay'] = args.fc_wd    # 全连接层微弱正则
        else:  # BN层和其他层
            param_group['weight_decay'] = 0             # 无显式正则
    
    # 3. 使用AdamW优化器（关键修改！）
    optimizer = torch.optim.AdamW(
        opt_params_groups,
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        # weight_decay参数不再全局设置，因为已分层设置
    )
    
    # 4. 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    # 5. 训练循环（添加warmup逻辑）
    best_acc = 0
    logger = get_logger(os.path.join('ckpt', args.log + '.log'))
    
    for epoch in range(args.epochs):
        # Warmup阶段禁用TempBalance
        if epoch < args.warmup_epochs:
            for pg in optimizer.param_groups:
                pg['lr'] = args.lr  # 使用初始学习率
        else:
            current_global_lr = scheduler.get_last_lr()[0]
            tb_scheduler.step(optimizer, current_global_lr)
        
        # 训练和验证
        loss, acc = train(parallel_model, device, train_loader, criterion, optimizer, epoch, args)
        facc = test(parallel_model, test_loader, device)
        
        # 日志记录（添加参数统计）
        logger.info(f'Epoch:[{epoch}/{args.epochs}] Loss={loss:.5f} TrainAcc={acc:.3f} TestAcc={facc:.3f}')
        logger.info(f'Current LRs: {[pg["lr"] for pg in optimizer.param_groups[:3]]}')  # 打印前3层学习率
        logger.info(f'Current WDs: {[pg["weight_decay"] for pg in optimizer.param_groups[:3]]}')
        
        scheduler.step()
        
        # if facc > best_acc:
        #     best_acc = facc
        #     torch.save(parallel_model.module.state_dict(), os.path.join('ckpt', args.log + '.pth'))
            