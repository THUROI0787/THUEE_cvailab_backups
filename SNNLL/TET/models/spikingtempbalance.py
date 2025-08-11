import torch
import sys
import torch.nn as nn
import math
import pandas as pd
import numpy as np
from operator import itemgetter



class Tempbalance(object):
    def __init__(self, 
                    net, 
                    EVALS_THRESH=1e-5,  # 默认值改为1e-5适应SNN
                    bins=100, 
                    conv_norm=0.3,  # 默认值降低以适应脉冲稀疏性
                    pl_fitting='fix-finger',  # 默认改为fix-finger
                    xmin_pos=2,
                    filter_zeros=True,  # 默认开启过滤
                    remove_first_layer=True,
                    remove_last_layer=True,
                    eigs_thresh=30,  # 降低阈值
                    esd_metric_for_tb='alpha',
                    assign_func='tb_linear_map',
                    lr_min_ratio=0.2,  # 扩大调整范围
                    lr_max_ratio=3.0,
                    batchnorm=True,
                    batchnorm_type='name',
                    layernorm=False,
                    time_reduce='mean'):  # 新增时间维度处理方式
        """init function
        Args:
            net (nn.module):             net to train
            EVALS_THRESH (float, ):      threshold to filter small eigenvalue. Defaults to 0.00001.
            bins (int, int):             ESD bins. Defaults to 100.
            conv_norm (float, ):         conv norm. Defaults to 0.5.
            pl_fitting (str, ):          powerlaw fitting method. Defaults to median, ['median', 'goodness-of-fit', 'fix-finger']
            xmin_pos (int, ):            set the position of minimum eigenvalue in the tail. Defaults to 2.
            filter_zeros (bool, ):       filter small eigenvalues or not. Defaults to False.
            remove_first_layer (bool, ): whether exclude first layer in TB. Defaults to True.
            remove_last_layer (bool, ): whether exclude last layer in TB. Defaults to True.
            esd_metric_for_tb (str, ): metric for TB scheduling. Defaults to 'alpha'.
            assign_func (str, ):         learning rate assignment function. Defaults to 'tb_linear_map'.
            lr_min_ratio (float, ):      learning rate lower bound. Defaults to 0.5.
            lr_max_ratio (float, ):       learning rate upper bound. Defaults to 1.5.
            batchnorm (bool, ):          whether adjust batch norm learning rate using TB. Defaults to True.
            batchnorm_type (str, ):      how to set learning rate for batchnorm layers
            layernorm (bool, ):          whether adjust layer norm learning rate using TB. Defaults to True.
        """
        self.net = net
        self.EVALS_THRESH = EVALS_THRESH
        self.bins = bins
        self.conv_norm = conv_norm
        self.pl_fitting = pl_fitting
        self.xmin_pos = xmin_pos
        self.filter_zeros = filter_zeros
        self.remove_first_layer = remove_first_layer
        self.remove_last_layer = remove_last_layer
        self.eigs_thresh = eigs_thresh
        self.esd_metric_for_tb = esd_metric_for_tb
        self.assign_func = assign_func
        self.lr_min_ratio = lr_min_ratio
        self.lr_max_ratio = lr_max_ratio
        self.batchnorm = batchnorm
        self.layernorm = layernorm
        self.bn_to_conv = {}
        self.ln_to_linear = {}
        self.time_reduce = time_reduce
        # print('EVALS_THRESH',  self.EVALS_THRESH, type(self.EVALS_THRESH) )
        # print('bins',  self.bins, type(self.bins) )
        # print('conv_norm',  self.conv_norm, type(self.conv_norm) )
        # print('pl_fitting',  self.pl_fitting, type(self.pl_fitting) )
        # print('xmin_pos',  self.xmin_pos, type(self.xmin_pos) )
        # print('filter_zeros',  self.filter_zeros, type(self.filter_zeros) )
        # print('remove_first_layer',  self.remove_first_layer, type(self.remove_first_layer) )
        # print('remove_last_layer',  self.remove_last_layer, type(self.remove_last_layer) )
        # print('esd_metric_for_tb',  self.esd_metric_for_tb, type(self.esd_metric_for_tb) )
        # print('assign_func',  self.assign_func, type(self.assign_func) )
        # print('lr_min_ratio',  self.lr_min_ratio, type(self.lr_min_ratio) )
        # print('lr_max_ratio',  self.lr_max_ratio, type(self.lr_max_ratio) )
        # print('batchnorm',  self.batchnorm, type(self.batchnorm) )
        
        if batchnorm and batchnorm_type == 'name':
            # let the batch norm layer change lr corresponding to the layer
            # with the same layer name 
            longname_lst = []
            for name, m in self.net.named_modules():
                if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                    longname_lst.append(name)
            for name, module in self.net.named_modules():
                if isinstance(module, nn.BatchNorm2d) \
                        and name.replace('bn', 'conv') in longname_lst:
                    self.bn_to_conv[name] = name.replace('bn', 'conv')
                    
        elif batchnorm and batchnorm_type == 'order':
            # let the batch norm layer change lr corresponding to the 
            # conv layer before current layer
            longname_lst = []
            type_lst = []
            for name, module in self.net.named_modules():
                if isinstance(module, nn.Conv2d):
                    longname_lst.append(name)
                    type_lst.append('nn.Conv2d')
                if isinstance(module, nn.BatchNorm2d):
                    if type_lst[-1] == 'nn.Conv2d':
                        self.bn_to_conv[name] = longname_lst[-1]
                    longname_lst.append(name)
                    type_lst.append('nn.BatchNorm2d')
        
        if self.layernorm:
            longname_lst = []
            type_lst = []
            for name, module in self.net.named_modules():
                if isinstance(module, nn.Linear):
                    longname_lst.append(name)
                    type_lst.append('nn.Linear')
                if isinstance(module, nn.LayerNorm):
                    if type_lst[-1] == 'nn.Linear':
                        self.ln_to_linear[name] = longname_lst[-1]
                    longname_lst.append(name)
                    type_lst.append('nn.LayerNorm')
            
    def print_layer_alphas(self):
        """打印所有层的名称和对应的alpha值"""
        metrics = self.net_esd_estimator()
        layer_stats = pd.DataFrame({key: metrics[key] for key in metrics if key != 'eigs'})
        
        print("\n===== Layer-wise Alpha Values =====")
        for _, row in layer_stats.iterrows():
            print(f"Layer: {row['longname']:30} | Alpha: {row['alpha']:.4f} | Spectral Norm: {row['spectral_norm']:.4f}")
        print("=================================\n")
        
    def build_optimizer_param_group(self, untuned_lr=0.1, initialize=True):
        """build the parameter group for optimizer

        Args:
            untuned_lr (float, ): global learning rate that is not tuned. Defaults to 0.1.
            initialize (bool, ): if True, build a list of dictionary, if False, build a list of learning rate . Defaults to True.

        Returns:
            _type_: _description_
        """
        metrics = self.net_esd_estimator()
        layer_stats = pd.DataFrame({key:metrics[key] for key in metrics if key!='eigs'})
        
        if self.remove_first_layer:
            layer_stats = layer_stats.drop(labels=0, axis=0)
            # index must be reset otherwise may delete the wrong row 
            layer_stats.index = list(range(len(layer_stats[self.esd_metric_for_tb])))
        if self.remove_last_layer:
            layer_stats = layer_stats.drop(labels=len(layer_stats) - 1, axis=0)
            # index must be reset otherwise may delete the wrong row 
            layer_stats.index = list(range(len(layer_stats[self.esd_metric_for_tb])))
        
        # remove layers with number of eigs less than a threshold
        layer_stats = layer_stats[layer_stats['eigs_num'] >= self.eigs_thresh]
        layer_stats.index = list(range(len(layer_stats[self.esd_metric_for_tb])))
        
        metric_scores = np.array(layer_stats[self.esd_metric_for_tb])
        scheduled_lr = self.get_layer_temps(assign_func=self.assign_func, 
                                            metric_scores=metric_scores, 
                                            untuned_lr=untuned_lr)
        
        layer_stats['scheduled_lr'] = scheduled_lr
        layer_name_to_tune = list(layer_stats['longname'])
        opt_params_groups = []
        params_to_tune_ids = []
        layer_count = 0
        # these params should be tuned
        for name, module in self.net.named_modules():
            # these are the conv layers analyzed by ESD
            if name in layer_name_to_tune:
                # params = list(module.parameters())  # ??
                params_to_tune_ids += list(map(id, module.parameters()))
                scheduled_lr = layer_stats[layer_stats['longname'] == name]['scheduled_lr'].item()
                if initialize:
                    # append a dictionary for initialize optimizer
                    opt_params_groups.append({'params': module.parameters(), 'lr': scheduled_lr, 'name': name})
                else:
                    # append tuned learning rate 
                    opt_params_groups.append(scheduled_lr)
                layer_count += 1
            # decide should we tune the batch norm accordingly
            elif self.batchnorm \
                and isinstance(module, nn.BatchNorm2d) \
                    and name in self.bn_to_conv \
                        and self.bn_to_conv[name] in layer_name_to_tune:
                
                params_to_tune_ids += list(map(id, module.parameters()))
                scheduled_lr = layer_stats[layer_stats['longname'] == self.bn_to_conv[name]]['scheduled_lr'].item()
                if initialize:
                    # append a dictionary for initialize optimizer
                    opt_params_groups.append({'params': module.parameters(), 'lr': scheduled_lr})
                else:
                    # append tuned learning rate 
                    opt_params_groups.append(scheduled_lr)
                layer_count += 1
            
            elif self.layernorm \
                and isinstance(module, nn.LayerNorm) \
                    and name in self.ln_to_linear \
                        and self.ln_to_linear[name] in layer_name_to_tune:
                
                params_to_tune_ids += list(map(id, module.parameters()))
                scheduled_lr = layer_stats[layer_stats['longname'] == self.ln_to_linear[name]]['scheduled_lr'].item()
                if initialize:
                    opt_params_groups.append({'params': module.parameters(), 'lr': scheduled_lr})
                else:
                    opt_params_groups.append(scheduled_lr)
                layer_count += 1
        
        if initialize:
            # those params are untuned
            untuned_params = \
                filter(lambda p: id(p) not in params_to_tune_ids, self.net.parameters())
            opt_params_groups.append({'params': untuned_params, 'lr': untuned_lr, 'name': 'untuned'}) 
            return opt_params_groups, layer_count
        else:
            return opt_params_groups, layer_count
    
    def step(self, optimizer, untuned_lr):
        opt_params_groups, layer_count = \
            self.build_optimizer_param_group(untuned_lr=untuned_lr, initialize=False)
        for index, param_group in enumerate(optimizer.param_groups):
            if index <= layer_count - 1:
                param_group['lr'] = opt_params_groups[index]
            else:
                param_group['lr'] = untuned_lr
                
    def net_esd_estimator(self, verbose=False):
        """SNN适配的完整ESD估计函数，支持时空卷积层"""
        results = {
            'alphahat': [], 'alpha': [], 'spectral_norm': [],
            'D': [], 'longname': [], 'eigs': [], 'norm': [], 'eigs_num': []
        }
        
        for name, m in self.net.named_modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                matrix = m.weight.data.clone()
                
                # ===== 1. 权重矩阵预处理 =====
                if isinstance(m, nn.Conv2d):
                    # 处理时空卷积 [T,C_out,C_in,K,K] 或普通卷积 [C_out,C_in,K,K]
                    if matrix.dim() == 5:  # 时空卷积
                        if self.time_reduce == 'mean':
                            matrix = matrix.mean(dim=0)  # [C_out,C_in,K,K]
                        else:  # 'flatten'
                            matrix = matrix.permute(1,0,2,3,4).flatten(1,2)  # [C_out, T*C_in, K, K]
                    
                    # 通用卷积归一化处理
                    matrix = torch.flatten(matrix, start_dim=2) * math.sqrt(self.conv_norm)
                    matrix = matrix.transpose(1, 2).transpose(0, 1)  # [C_in*K*K, C_out]
                
                elif isinstance(m, nn.Linear):
                    matrix = matrix.T  # [in_features, out_features]
                
                # ===== 2. 特征值计算 =====
                eigs = torch.square(torch.linalg.svdvals(matrix).flatten())
                eigs, _ = torch.sort(eigs, descending=False)
                
                # SNN专用过滤：更高阈值
                if self.filter_zeros:
                    nz_eigs = eigs[eigs > max(self.EVALS_THRESH, 1e-6)]
                    eigs = nz_eigs if len(nz_eigs) > 0 else eigs
                    N = len(eigs)
                else:
                    N = len(eigs)
                
                # ===== 3. 幂律分布拟合 =====
                log_eigs = torch.log(eigs)
                final_alpha, final_D = 1.0, 1.0  # 默认值
                
                if self.pl_fitting == 'median':
                    # 中位数拟合方法
                    i = int(N / self.xmin_pos)
                    xmin = eigs[i]
                    n = float(N - i)
                    seq = torch.arange(n, device=eigs.device)
                    final_alpha = 1 + n / (torch.sum(log_eigs[i:]) - n * log_eigs[i])
                    final_D = torch.max(torch.abs(
                        1 - (eigs[i:] / xmin) ** (-final_alpha + 1) - seq / n
                    )).item()
                    final_alpha = final_alpha.item()
                
                elif self.pl_fitting == 'fix-finger':
                    # 固定指定位形拟合
                    hist_logeigs = torch.log10(eigs)
                    min_e, max_e = hist_logeigs.min(), hist_logeigs.max()
                    counts = torch.histc(hist_logeigs, self.bins, min=min_e, max=max_e)
                    boundaries = torch.linspace(min_e, max_e, self.bins + 1, device=eigs.device)
                    ih = torch.argmax(counts)
                    xmin2 = 10 ** boundaries[ih]
                    xmin_min = 0.95 * xmin2
                    xmin_max = 1.5 * xmin2
                    
                    alphas = torch.zeros(N-1, device=eigs.device)
                    Ds = torch.ones(N-1, device=eigs.device)
                    
                    for i, xmin in enumerate(eigs[:-1]):
                        if xmin < xmin_min or xmin > xmin_max:
                            continue
                        
                        n = float(N - i)
                        seq = torch.arange(n, device=eigs.device)
                        alpha = 1 + n / (torch.sum(log_eigs[i:]) - n * log_eigs[i])
                        alphas[i] = alpha
                        if alpha > 1:
                            Ds[i] = torch.max(torch.abs(
                                1 - (eigs[i:] / xmin) ** (-alpha + 1) - seq / n
                            ))
                    
                    valid_indices = (alphas > 1) & (Ds < 1)
                    if valid_indices.any():
                        min_D_index = torch.argmin(Ds[valid_indices])
                        final_alpha = alphas[valid_indices][min_D_index].item()
                        final_D = Ds[valid_indices][min_D_index].item()
                
                # ===== 4. 结果记录 =====
                spectral_norm = eigs[-1].item()
                results['spectral_norm'].append(spectral_norm)
                results['alphahat'].append(final_alpha * math.log10(spectral_norm))
                results['norm'].append(eigs.sum().item())
                results['alpha'].append(final_alpha)
                results['D'].append(final_D)
                results['longname'].append(name)
                results['eigs'].append(eigs.cpu().numpy())
                results['eigs_num'].append(N)
                
                if verbose:
                    print(f"Layer {name}: alpha={final_alpha:.3f}, "
                        f"spectral_norm={spectral_norm:.3e}, "
                        f"nz_eigs={N}/{len(eigs)}")
        
        return results
    
    
    def get_layer_temps(self, assign_func, metric_scores, untuned_lr):
        n = len(metric_scores)
        idx = [i for i in range(n)]
        temps = np.array([untuned_lr] * n)
        
        if assign_func == 'tb_linear_map':
            lr_range = [self.lr_min_ratio * untuned_lr,  self.lr_max_ratio * untuned_lr]
            score_range = [min(metric_scores),  max(metric_scores)]
            temps = np.interp(metric_scores, score_range, lr_range)

        elif assign_func == 'tb_sqrt':
            temps = np.sqrt(metric_scores)/np.sum(np.sqrt(metric_scores)) * n * untuned_lr

        elif assign_func == 'tb_log2':
            temps = np.log2(metric_scores)/np.sum(np.log2(metric_scores)) * n * untuned_lr

        elif assign_func == 'tb_step':
            idxes = np.argsort(metric_scores)
            unsort_temps = [untuned_lr * (self.lr_min_ratio + (self.lr_max_ratio - self.lr_min_ratio) * i / n) for i in range(n)]
            temps = [value for _, value in sorted(list(zip(idxes, unsort_temps)), key=itemgetter(0))]
        
        else:
            raise NotImplementedError
        
        return temps
    
    


# print('--------------------')
# longname_lst = []
# type_lst = []
# bn_to_conv = {}
# for name, module in self.net.named_modules():
#     if isinstance(module, nn.Conv2d):
#         longname_lst.append(name)
#         type_lst.append('nn.Conv2d')
#     if isinstance(module, nn.BatchNorm2d):
#         if 'nn.Conv2d' == type_lst[-1]:
#             bn_to_conv[name] = longname_lst[-1]
#         longname_lst.append(name)
#         type_lst.append('nn.BatchNorm2d')
# for key in bn_to_conv:
#     print(f"{key} -> {bn_to_conv[key]}")
# print('--------------------')