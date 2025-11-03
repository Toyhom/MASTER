#!/bin/bash
#SBATCH -p q_intel_share_L20      # 指定分区
#SBATCH -n 2                        # 分配2个任务
#SBATCH --gpus=2                  # 请求2块GPU资源
#SBATCH -o eval.out                  # 标准输出文件
#SBATCH --job-name=CODEQA_eval             # 作业名称
#SBATCH --error=eval.err             # 错误日志文件
export MKL_SERVICE_FORCE_INTEL=1
export MKL_THREADING_LAYER=GNU
evalplus.evaluate --model "AI_School_main_vllm/final_model/merge_model/without_make_error_LoRA_llama_model-base" \
                  --dataset mbpp             \
                  --backend vllm                         \
                  --greedy