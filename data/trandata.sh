#!/bin/bash
#SBATCH -p q_intel_share_L20        # 指定分区
#SBATCH -n 1                        # 分配2个任务
#SBATCH -o dld.out                  # 标准输出文件
#SBATCH --error=dld.err             # 错误日志文件
#SBATCH --job-name=dld_data              # 作业名称
#SBATCH --nodelist=L20003

# modelscope download --dataset swift/OpenHermes-2.5 --local_dir ./OpenHermes-2.5
# modelscope download --dataset opencompass/mmlu --local_dir ./eval_datasets/mmlu
# modelscope download --dataset modelscope/R1-Distill-Math-Test --local_dir ./eval_datasets/R1-Distill-Math-Test
# python trandata.py
# modelscope download --dataset opencompass/ai2_arc --local_dir ./ai2_arc
export HF_ENDPOINT=https://hf-mirror.com
git clone https://huggingface.co/datasets/allenai/sciq