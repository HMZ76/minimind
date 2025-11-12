"""
训练工具函数集合（适配昇腾NPU）
"""
import os
import random
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler
from transformers import AutoTokenizer
from model.model_minimind import MiniMindForCausalLM


def is_main_process():
    """判断是否为主进程（仅主进程执行打印等操作）"""
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content):
    """日志打印函数（仅主进程输出）"""
    if is_main_process():
        print(content)


def get_lr(current_step, total_steps, lr):
    """学习率调度（余弦退火 + 预热）"""
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))


def init_distributed_mode():
    """初始化分布式环境（适配昇腾NPU）"""
    # 检查环境变量判断是否启用分布式
    if "RANK" not in os.environ:
        Logger("未检测到分布式环境变量，使用单卡模式")
        return 0

    # 验证NPU可用性
    if not torch.npu.is_available():
        raise RuntimeError("NPU设备不可用，请检查昇腾环境配置")

    # 初始化分布式进程组（HCCL为昇腾专用通信后端）
    rank = int(os.environ["RANK"])
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    dist.init_process_group(
        backend="hccl",
        init_method="env://",
        rank=rank,
        world_size=world_size
    )

    # 设置当前进程的NPU设备
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)
    
    # 启用NPU编译优化（提升计算效率）
    torch.npu.set_compile_mode(jit_compile=True)
    
    Logger(f"分布式初始化完成：全局_rank={rank}，本地_rank={local_rank}，总卡数={world_size}")
    return local_rank


def setup_seed(seed: int):
    """设置随机种子（保证NPU分布式训练一致性）"""
    # 每个进程使用偏移种子，避免数据增强重叠
    if dist.is_initialized():
        seed += dist.get_rank()
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    torch.npu.manual_seed_all(seed)  # 多卡种子同步
    
    # NPU不支持cuDNN相关配置，移除原GPU参数
    Logger(f"已设置随机种子：{seed} (进程{dist.get_rank() if dist.is_initialized() else 0})")


def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None, 
                 epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    """模型 checkpoint 保存/加载（适配NPU内存特性）"""
    os.makedirs(save_dir, exist_ok=True)
    moe_suffix = '_moe' if lm_config.use_moe else ''
    ckp_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_suffix}.pth'
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_suffix}_resume.pth'

    if model is not None:
        # 保存模型状态
        from torch.nn.parallel import DistributedDataParallel
        # 获取模型参数（DDP模式取module，避免保存冗余的DDP包装参数）
        state_dict = model.module.state_dict() if isinstance(model, DistributedDataParallel) else model.state_dict()
        
        # NPU上先转移到CPU再保存，减少设备内存占用
        state_dict = {k: v.cpu().half() for k, v in state_dict.items()}
        
        # 原子操作保存，避免断点损坏
        ckp_tmp = ckp_path + '.tmp'
        torch.save(state_dict, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)
        Logger(f"模型权重已保存至：{ckp_path}")

        # 构建恢复数据（包含优化器、训练状态等）
        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict() if optimizer else None,
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb.run.id if (wandb and hasattr(wandb, 'run')) else None
        }
        
        # 补充额外状态（如学习率调度器等）
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    if isinstance(value, DistributedDataParallel):
                        resume_data[key] = value.module.state_dict()
                    else:
                        resume_data[key] = value.state_dict()
                else:
                    resume_data[key] = value

        # 保存恢复点
        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        Logger(f"训练状态已保存至：{resume_path}")

    else:
        # 加载恢复点
        if os.path.exists(resume_path):
            # 加载到当前NPU设备
            current_device = f'npu:{torch.npu.current_device()}'
            ckp_data = torch.load(resume_path, map_location=current_device)
            
            # 处理NPU数量变化的情况（自动转换step计数）
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'NPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
            
            Logger(f"已加载恢复点：{resume_path} (epoch={ckp_data['epoch']}, step={ckp_data['step']})")
            return ckp_data
        Logger(f"未找到恢复点：{resume_path}")
        return None


def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', save_dir='../out',device="npu"):
    """初始化模型和分词器（适配NPU设备）"""
    # 加载分词器（确保pad_token存在）
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        Logger(f"已自动设置pad_token为eos_token: {tokenizer.pad_token}")

    # 初始化模型
    model = MiniMindForCausalLM(lm_config)

    # 加载预训练权重
    if from_weight!= 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        
        if os.path.exists(weight_path):
            # 加载到当前NPU设备
            current_device = f'npu:{torch.npu.current_device()}'
            weights = torch.load(weight_path, map_location=current_device)
            model.load_state_dict(weights, strict=False)
            Logger(f"已加载权重：{weight_path}")
        else:
            Logger(f"警告：权重文件不存在 {weight_path}，将使用随机初始化")

    # 计算可训练参数数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Logger(f'模型可训练参数：{trainable_params / 1e6:.3f} 百万')

    # 移动模型到NPU
    model = model.to(f'npu:{torch.npu.current_device()}')
    return model, tokenizer


class SkipBatchSampler(Sampler):
    """支持跳过初始批次的采样器（用于断点续训）"""
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches
        Logger(f"采样器配置：批次大小={batch_size}，跳过初始批次={skip_batches}")

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        # 处理最后一个不完整批次
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)