#!/bin/bash
#SBATCH -p q_intel_share_L20        # 指定分区
#SBATCH -n 2                        # 分配2个任务
#SBATCH --gpus=2                  # 请求2块GPU资源
#SBATCH -o final_turn.out                  # 标准输出文件
#SBATCH --job-name=make_error_final_turn              # 作业名称
#SBATCH --error=final_turn.err             # 错误日志文件


python ../third_turn.py
