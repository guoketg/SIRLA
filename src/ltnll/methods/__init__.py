"""methods —— 方法机制（M1/M2/M3）的可替换实现。

基座（data / models / engine）**不依赖**这里；
机制只通过 `hooks.py` 的三个钩子插进训练循环（决策 D4）。
"""
