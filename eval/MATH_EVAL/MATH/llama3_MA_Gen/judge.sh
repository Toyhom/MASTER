#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 1                        # 分配2个任务
#SBATCH --gpus=2                  # 请求2块GPU资源
#SBATCH --gpus-per-task=2  # 为每个任务分配 4 张 GPU
#SBATCH -o judge.out                  # 标准输出文件
#SBATCH --job-name=GSM8K_judge             # 作业名称
#SBATCH --error=judge.err             # 错误日志文件
#SBATCH --nodelist=L20004

export CUDA_VISIBLE_DEVICES=0,1

python judge.py