# DCGAN 论文复现

基于 [Radford et al., ICLR 2016](https://arxiv.org/abs/1511.06434) 的 DCGAN 在 MNIST 数据集上的完整复现。

## 环境

- Python 3.7+
- TensorFlow 2.10
- matplotlib, numpy

## 快速运行

```bash
pip install -r requirements.txt
python dcgan/dcgan.py
```

生成图片保存在 `Keras-GAN/images/` 目录。

## 修改说明

| 文件 | 行号 | 修改 |
|------|------|------|
| `dcgan/dcgan.py` | L133-136 | D 两次 `train_on_batch` 合并为一次 (D/G 更新比 2:1 -> 1:1) |

## 训练结果

| 指标 | 值 | 状态 |
|------|-----|------|
| D loss | 0.52 ~ 0.79 | + |
| D accuracy | 51% ~ 78% | + |
| G loss | 0.81 ~ 1.32 | + |
| 最佳 epoch | 600+ | |

## 文件说明

| 文件 | 用途 |
|------|------|
| `dcgan/dcgan.py` | 训练脚本 (含修复) |
| `REPRODUCTION.md` | 完整复现报告 |
| `montage.py` | 对比图拼图脚本 |
| `images/failed_run_progression.png` | 失败训练对比图 |
| `images/successful_run_progression.png` | 成功训练对比图 |
| `Keras-GAN/images/mnist_*.png` | 成功 run 原始生成图 |

## 许可

基于 [eriklindernoren/Keras-GAN](https://github.com/eriklindernoren/Keras-GAN) (MIT License)。
