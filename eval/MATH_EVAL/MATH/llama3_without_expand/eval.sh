#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 2                        # 分配2个任务
#SBATCH --gpus=2                  # 请求2块GPU资源
#SBATCH -o eval.out                  # 标准输出文件
#SBATCH --job-name=MATHQA_eval             # 作业名称
#SBATCH --error=eval.err             # 错误日志文件
#SBATCH --nodelist=L20001
export HF_ENDPOINT=https://hf-mirror.com


python eval.py