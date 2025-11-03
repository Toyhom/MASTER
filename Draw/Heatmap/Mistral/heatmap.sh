#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 1                        # 分配2个任务
#SBATCH -o heatmap.out                  # 标准输出文件
#SBATCH --job-name=hetmap             # 作业名称
#SBATCH --error=heatmap.err             # 错误日志文件
#SBATCH --nodelist=L20003

python heatmap.py