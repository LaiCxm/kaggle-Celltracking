# Biohub - Cell Tracking During Development

这是 Biohub 在 Kaggle 举办的细胞追踪比赛。参赛者需要在胚胎发育的三维荧光显微镜时间序列中定位细胞、关联相邻帧中的同一细胞，并识别细胞分裂。

- **数据**：输入为 Zarr 格式的显微镜视频，按时间和三维空间组织。训练集提供 GEFF 格式的稀疏细胞轨迹标注。
- **评估指标**：调整后的边 Jaccard 分数加上 0.1 倍的分裂 Jaccard 分数，分别衡量轨迹连接和分裂事件的预测质量。
- **提交格式**：CSV 文件。`node` 行记录细胞的时空坐标 `t, z, y, x`，`edge` 行通过 `source_id` 和 `target_id` 表示相邻帧之间的连接。

[Kaggle 比赛页面](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development)
