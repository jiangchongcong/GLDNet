import argparse
import torch
import time
from os import path as osp

# 导入 BasicSR 的核心组件
from basicsr.archs import build_network
from basicsr.utils.options import parse_options


def count_parameters(model):
    """计算模型的可训练参数量 (单位：M)"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def profile_from_yml(yml_path, lr_height=256, lr_width=256, num_runs=50, warmup_runs=10):
    # 1. 解析 YAML 配置文件
    # 传入 is_train=False，它会自动忽略 train 相关的配置，只提取 network_g
    opt, _ = parse_options(yml_path, is_train=False)
    net_opt = opt['network_g']
    scale = opt.get('scale', 1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 根据 YAML 中的 network_g 自动构建模型 (跳过 DataLoader 和 Validation)
    model = build_network(net_opt).to(device)
    model.eval()

    # 3. 准备 Dummy Input
    in_chans = net_opt.get('in_chans', 3)
    dummy_input = torch.randn(1, in_chans, lr_height, lr_width).to(device)

    hr_height, hr_width = lr_height * scale, lr_width * scale

    print(f"\n{'='*60}")
    print(f"🚀 Profiling Experiment: {opt['name']}")
    print(f"Network Architecture : {net_opt['type']}")
    print(f"Upscale Factor       : x{scale}")
    print(
        f"Input Shape (LR)     : {dummy_input.shape}  ->  Output (HR): ({1}, {in_chans}, {hr_height}, {hr_width})")
    print(f"{'='*60}")

    # 4. 网络预热 (消除 CUDA 冷启动误差)
    print(f"Warming up for {warmup_runs} iterations...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)

    # 5. 重置显存统计并开始测速
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Measuring Latency & Memory for {num_runs} iterations...")
    torch.cuda.synchronize()
    start_time = time.time()

    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)

    torch.cuda.synchronize()
    end_time = time.time()

    # 6. 计算最终结果
    avg_latency_ms = ((end_time - start_time) / num_runs) * 1000
    params_m = count_parameters(model)

    print("\n" + "-" * 60)
    print("📊 Ablation Metrics Result:")
    print(f"-- Parameters      : {params_m:.2f} M")
    print(f"-- Average Latency : {avg_latency_ms:.2f} ms")

    if device.type == 'cuda':
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"-- Peak GPU Memory : {peak_memory_mb:.2f} MB")
    print("-" * 60 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, required=True,
                        help='Path to your test YAML config file.')
    # 默认测试 LR=256x256，对应生成 1024x1024 的 HR 图像
    parser.add_argument('--h', type=int, default=180, help='LR Input height')
    parser.add_argument('--w', type=int, default=320, help='LR Input width')
    args = parser.parse_args()

    profile_from_yml(args.opt, lr_height=args.h, lr_width=args.w)
