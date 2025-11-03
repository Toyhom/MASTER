#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 2                        # 分配2个任务
#SBATCH -o dld.out                  # 标准输出文件
#SBATCH --job-name=dld         # 作业名称
#SBATCH --error=dld.err             # 错误日志文件
#SBATCH --nodelist=L20003
modelscope download --model sentence-transformers/all-mpnet-base-v2 --local_dir ./all-mpnet-base-v2