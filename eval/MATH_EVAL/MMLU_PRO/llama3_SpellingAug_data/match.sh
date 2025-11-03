#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 1                        # 分配2个任务
#SBATCH -o match.out                  # 标准输出文件
#SBATCH --job-name=match             # 作业名称
#SBATCH --error=match.err             # 错误日志文件

python match.py