# 数据与管线验证记录

## 2026-12-18：IR069 首批真实文件检查

文件：`ir069/2018/SEVIR_IR069_RANDOMEVENTS_2018_0101_0430.h5`

```text
root keys: ['id', 'ir069']
ir069 shape: (545, 192, 192, 49), dtype=int16, chunks=None, compression=None
catalog rows for this file: 545 (unique ids: 541)
catalog file_index = 0..544
HDF5 'id' dataset order == catalog id order
sampled 8 events: no missing; valid value range [-6408, -2243] (int16)
max |catalog pct_missing - measured pct_missing| = 0
```

另外抽查了 catalog 中 `pct_missing > 0` 的事件，例如
`R18041208257288`（`pct_missing=0.091037326`）在 HDF5 中按 int16 最小值统计的缺失比例为
`164444 / (192*192*49) = 0.091037326`，与 catalog 精确一致。

第一个时间块（2018-01-01..04-30 随机事件，537 个三模态事件）的 IR069 训练集统计已实际计算：
有效像素 966,984,278 个，物理单位 mean = -38.036 °C，std = 11.318 °C。

结论：IR 的 HDF5 布局、catalog `file_index` 索引、`id` 顺序及缺失值编码
（int16 最小值 -32768）均已通过真实数据验证。VIL（uint8、255 缺失）待 VIL
文件下载完成后用同一脚本验证。

验证命令：

```bash
~/venv/bin/python scripts/check_raw_file.py \
  /data4/liaozheyu/data/sevir/ir069/2018/SEVIR_IR069_RANDOMEVENTS_2018_0101_0430.h5 \
  --modality ir069 --events 8 \
  --catalog /data4/liaozheyu/data/sevir/CATALOG.csv
```

## 2026-12-18：合成 pipeline smoke

- 384×384、batch 4、AMP 的 GPU shape test 通过（单卡 RTX 5090，峰值约 25.7 GB）。
- 合成 SEVIR-layout 数据上完整跑过 `train.py → evaluate.py`：3 个 optimizer
  step、checkpoint、`metrics.jsonl`、按 lead time 的 MSE/MAE 均已生成。
- 这些是管线验证，不是模型效果结论。
