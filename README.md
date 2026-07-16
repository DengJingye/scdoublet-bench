# scDoublet-Bench

单细胞双细胞检测评测与参数优化工具。从 `SCKG-Agent` 的 synthetic doublet probe、Scrublet wrapper、科学评测和 Pareto 决策模块抽取。

## 快速运行

```bash
python -m pip install -e .
scdoublet-bench demo --output outputs/demo
```

演示会生成维护者批准的合成原始计数矩阵，构造 homotypic/heterotypic synthetic doublets，真实运行 Scrublet，计算 AUROC、AUPRC、Precision、Recall、F1 和 Bootstrap 区间，并输出 JSON/HTML。

核心 API 还支持开发集选择阈值、评估集冻结阈值，以及从多个工具/配置的性能、稳定性、成功率和资源指标中执行 Pareto 决策。

## 软件边界

本仓库只处理双细胞检测问题；批次整合指标属于 `scbatch-select`。受控进程权限、用户审批和失败修复属于未来独立的 `bioexec-guard`，不在此复制。
