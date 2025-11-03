#!/bin/bash
#SBATCH -p q_intel_share_A6000        # 指定分区
#SBATCH -n 4                        # 分配2个任务
#SBATCH --gpus=4                  # 请求2块GPU资源
#SBATCH -o second_turn.out                  # 标准输出文件
#SBATCH --job-name=make_error_second_turn              # 作业名称
#SBATCH --error=second_turn.err             # 错误日志文件


python ../second_turn.py
