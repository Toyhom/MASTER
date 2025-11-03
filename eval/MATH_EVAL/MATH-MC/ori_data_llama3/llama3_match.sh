#!/bin/bash
#SBATCH -p q_intel_share_A6000      # 指定分区
#SBATCH -n 4                        # 分配2个任务
#SBATCH -o llama_match.out                  # 标准输出文件
#SBATCH --job-name=match             # 作业名称
#SBATCH --error=llama_match.err             # 错误日志文件

python llama3_match.py