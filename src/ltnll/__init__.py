"""论文线代码：长尾 + 噪声标签（LTNLL）。

子包：
    data     —— 长尾构造 / 噪声注入 / 统一 Dataset（G1、G2）
    models   —— CLIP ViT-B/16 图像编码器 + LoRA（G3）
    methods  —— 去噪 / 长尾机制（可替换钩子）
    engine   —— 训练 / 评估循环（G3）
    tools    —— 日志 / 出图（G5）
"""
