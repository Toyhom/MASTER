#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 1                        # 分配2个任务
#SBATCH -o llama_match.out                  # 标准输出文件
#SBATCH --job-name=llama_match             # 作业名称
#SBATCH --error=llama_match.err             # 错误日志文件
#SBATCH --nodelist=L20003
export HF_ENDPOINT=https://hf-mirror.com
python llama3_match.py