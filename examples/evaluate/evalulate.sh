#!/bin/bash

# 设置要评估的数据集列表，可随时修改
datasets=("gaokao" "mawps" "svamp" "gsm8k-platinum" "math500" "logiqa")

# 设置默认GPU编号（可改成参数）
export CUDA_VISIBLE_DEVICES=4

# 循环评估每个数据集
for dataset in "${datasets[@]}"; do
    echo "==============================="
    echo "Evaluating on dataset: $dataset"
    echo "==============================="

    python acc_evaluate.py --data-source "$dataset"
done
echo "All evaluations completed."