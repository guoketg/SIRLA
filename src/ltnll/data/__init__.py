"""(G1/G2) 数据层：长尾划分、噪声注入、统一 Dataset。

对外核心：
    make_lt.py       —— 按指数衰减生成长尾划分（IF=10/50/100）
    inject_noise.py  —— 注入 sym / asym / joint 噪声，固定 seed，导出噪声索引
    build_real.py    —— **真实噪声集**（WebFG-496 / Food-101N / WebVision）→ manifest（G1 扩展）
    datasets.py      —— 统一读 manifest 的 LTNLLDataset（训练/评估唯一数据入口）
    transforms.py    —— CLIP 归一化 + 训练增强（所有数据集共用）

⚠️ `-1` 契约（决策 D7）：真实噪声集 `clean_label == is_noisy == -1`
（`manifest.UNKNOWN`），下游先用 `ds.has_clean` 判断，不要把 -1 当类别索引。
"""
