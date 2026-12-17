"""engine —— 训练 / 评估循环（G3）。

- `train.py`：vanilla fine-tune 骨架（LoRA + 线性头），机制通过 `methods.hooks` 接入；
- `evaluate.py`：overall + Many/Med/Few 分组精度（论文必报口径）。
"""
