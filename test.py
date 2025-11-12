import torch
import torch.distributed as dist
import os

def main():
    # 初始化分布式（NPU用hccl后端）
    dist.init_process_group(backend="hccl")
    
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)  # 绑定NPU设备
    device = torch.device(f"npu:{local_rank}")
    
    # 其他逻辑同上...
    x = torch.tensor([local_rank], device=device)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    if dist.get_rank() == 0:
        print(f"NPU 求和结果: {x.item()}")

if __name__ == "__main__":
    main()