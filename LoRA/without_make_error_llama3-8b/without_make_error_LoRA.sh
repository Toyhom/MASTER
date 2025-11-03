#!/bin/bash
#SBATCH -p q_intel_share_L20     # 指定分区
#SBATCH -n 2                        # 分配2个任务
#SBATCH --gpus=2                 # 请求2块GPU资源
#SBATCH -o without_make_error_LoRA_llama.out                  # 标准输出文件
#SBATCH --job-name=without_make_error_LoRA_llama             # 作业名称
#SBATCH --error=without_make_error_LoRA_llama.err             # 错误日志文件
export NCCL_P2P_DISABLE=1
CUDA_VISIBLE_DEVICES=0,1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

FORCE_TORCHRUN=1 llamafactory-cli train examples/train_lora/without_make_error.yaml
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GRADIO_SHARE=1 GRADIO_SERVER_PORT=7860 llamafactory-cli webui



