#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 2                        # 分配2个任务
#SBATCH --gpus=2                  # 请求2块GPU资源
#SBATCH -o judge.out                  # 标准输出文件
#SBATCH --job-name=JUDGE_eval             # 作业名称
#SBATCH --error=judge.err             # 错误日志文件

evaluate_functional_correctness samples_cleaned.jsonl