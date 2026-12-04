# Third-party notices / 第三方通知

本文件记录 64-QMF / 77-hybrid 滤波器组表（`src/hrtf/public_filterbank.h`、
`src/joc_core/qmf_tables.h`）与 JOC Huffman 表（`src/joc_bitstream/joc_huffman_tables.h`）
的公开标准来源，以及 HRTF 数据与专利的边界说明。

## 公开标准来源

64-QMF → 77-hybrid 结构与 13-tap 低带 prototype 定义于
[3GPP TS 26.405 / ETSI TS 126 405](https://www.etsi.org/deliver/etsi_ts/126400_126499/126405/06.00.00_60/ts_126405v060000p.pdf)
第 5.2.2 节（Table 1 的 $Q=8$/$Q=4$ 系数，delay 6）：

$$
G_q^p[n] = g^p[n] \cdot \exp\Bigl(j\,\frac{2\pi}{Q^p}\bigl(q + \tfrac{1}{2}\bigr)(n - 6)\Bigr)
$$

64-band QMF analysis 即 ISO/IEC 14496-3/AMD1:2003 第 4.B.18.2 节的 MPEG-4
AAC/SBR 64 complex QMF bank；打包的 $64 \times 10$ 表是公开 640-tap prototype 的多相重排：

$$
A_{r,t} = \frac{(-1)^t}{128}\,c_{63 - r + 64t}
$$

QMF synthesis 表为 analysis 多相矩阵 $\mathbf{A}$ 的因果左逆
$\mathbf{A}\mathbf{W} = \mathbf{P}$（$\mathbf{P}$ 为 577-sample 延迟置换；
全链 $961 = 577 + 6 \times 64$），rank-4 分解存储：

$$
W_{b,l} = \sum_{r=1}^{4} t_{b,l,r}\,\mathbf{b}_{b,r}^{\top}
$$

hybrid synthesis 表为 77→64 重组：高频带恒等 $Y_{3+b} = X_{16+b}$，低频带：

$$
Y_p = \sum_{q \in C_p}\Bigl(\mathrm{Re}\,X_q + j\,s_q\,\mathrm{Im}\,X_q\Bigr), \qquad s_q \in \lbrace \pm 1 \rbrace
$$

相同数值可在 FFmpeg（`aacps_tablegen.h`、`aacsbrdata.h`）等公开实现中查到。

### AC-3 / E-AC-3 传输层与通道码表

`src/eac3_transport/eac3_reader.cpp` 的 AC-3 同步帧长度表由 A/52 的
`fscod`/`frmsizecod` 比特率表换算得到（48/44.1/32 kHz 三列），E-AC-3 帧长用标准
`frmsiz` 字段；`src/joc_bitstream/joc_parser.cpp` 的 16 bit `chanmap` 位表与 A/52
`acmod` 通道序来自 **ATSC A/52 Annex E**（等同 ETSI TS 102 366 Annex E）的
Table E2.5 / `chanmap` 定义，位置命名沿用 ETSI TS 103 420 的 JOC 名称
（Lb/Rb、Tfl/Tfr）。这些表是按公开标准写的数值，不含任何第三方实现代码。

## HRTF 数据与 `.jochrtf`

`.jochrtf` 含有特定源 SOFA/HRTF 数据集的变换系数与 delay；其使用、复制与再分发仍受源
数据集许可约束，权限不明确时应作为私有 cache 保存。本仓库不分发任何 HRTF 数据集。

## 专利说明

标准可公开获取不等于获准实施相关专利。
