#!/bin/bash
# 服务器部署脚本
# 用法:
#   bash deploy.sh                              # 显示文件清单
#   bash deploy.sh user@server                  # 传输文件
#   bash deploy.sh user@server --run            # 传输 + 启动

SERVER=${1:-""}
RUN_AFTER=${2:-""}

FILES=(
    # 核心实验
    "server_experiments/run_all.py"
    "split_dataset.py"

    # 深度修复 (关键!)
    "precompute_depth.py"
    "verify_depth.py"

    # 基线训练
    "baselines/server_train_ucolor.py"
    "baselines/server_train_watermamba.py"
    "baselines/server_eval_all.py"

    # 训练脚本 (已修改: 支持 --depth-dir)
    "train_naf.py"

    # 模型 (已修改: 防塌缩正则化)
    "models/naf_trainer.py"
)

echo "=========================================="
echo "服务器实验 — 部署清单"
echo "=========================================="
echo ""
echo "需要传输的文件:"
for f in "${FILES[@]}"; do
    if [ -f "$f" ]; then
        echo "  ✓ $f"
    else
        echo "  ✗ $f (不存在!)"
    fi
done

echo ""
echo "服务器端执行步骤:"
echo "  1. 预计算 UDCP 深度"
echo "     python precompute_depth.py"
echo ""
echo "  2. 验证深度质量"
echo "     python verify_depth.py --all"
echo ""
echo "  3. 创建数据划分"
echo "     python split_dataset.py --mode v2 --seeds 3"
echo ""
echo "  4. 训练 (使用新深度监督)"
echo "     python train_naf.py --depth-dir data/UIEB/depth_udcp --checkpoint-dir checkpoints/naf_v7_depthfix"
echo ""
echo "  5. 一键全跑"
echo "     python server_experiments/run_all.py --task all --gpu 0,1"

if [ -n "$SERVER" ]; then
    echo ""
    echo "传输到 $SERVER ..."
    for f in "${FILES[@]}"; do
        if [ -f "$f" ]; then
            echo "  scp $f $SERVER:/data/lyc/$f"
            scp "$f" "$SERVER:/data/lyc/$f"
        fi
    done
    echo "传输完成!"

    if [ "$RUN_AFTER" = "--run" ]; then
        echo ""
        echo "远程启动: 预计算深度 + 验证 + 训练"
        ssh "$SERVER" "cd /data/lyc && python precompute_depth.py && python verify_depth.py --all && python server_experiments/run_all.py --task all --gpu 0,1"
    fi
else
    echo ""
    echo "用法:"
    echo "  bash deploy.sh                              # 仅显示清单"
    echo "  bash deploy.sh user@192.168.1.100           # 传输文件"
    echo "  bash deploy.sh user@192.168.1.100 --run     # 传输 + 预计算 + 训练"
fi
