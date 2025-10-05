# 点云 Transformer 几何检索项目

本项目实现了一个基于点云 Transformer 的三维几何相似度检索原型，涵盖数据处理、模型训练与向量检索等完整流水线。代码结构模块化，便于在科研环境中快速迭代实验。

## 仓库结构

```
configs/           # 训练与检索配置文件
data/              # 数据加载与增强模块
models/            # 点云 Transformer 编码器与损失
train/             # 训练脚本与工具
retrieval/         # 特征索引与检索脚本
tools/             # 辅助脚本（点云采样、可视化等）
```

## 快速开始

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

2. **准备数据**
   - 将网格或点云数据放置在 `data/raw/`，使用 `tools/mesh_to_pointcloud.py` 对网格进行点云采样。
   - 或者自定义实现 `PointCloudDataset`，确保返回点坐标、法向量和标签。

3. **训练模型**
   ```bash
   python -m train.train --config configs/default.yaml
   ```

4. **构建索引并执行检索**
   ```bash
   python -m retrieval.build_index --config configs/default.yaml
   python -m retrieval.query --config configs/default.yaml --query_path path/to/query.ply
   ```

## 参考
- Zhao et al., "Point Transformer" (NeurIPS 2021)
- Wu et al., "DGCNN" (TOG 2019)
- Johnson et al., "Billion-scale similarity search with GPUs" (IEEE 2019)

