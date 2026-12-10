# Speaker Auto DSP（音箱 EQ 校准工具）

[![License: MIT](https://img.shields.io/github/license/BryleXia/speaker-auto-dsp)](LICENSE)
![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![DSP: minimum phase](https://img.shields.io/badge/DSP-minimum--phase-5C6B7A)
![Room target](https://img.shields.io/badge/room%20target-adapted%20Harman--nearfield-C37D4B)

[English](README.md)

一套把 [REW](https://www.roomeqwizard.com/) 频响测量数据转换成校正滤波器的脚本，
供 Windows 下的 [Equalizer APO](https://sourceforge.net/projects/equalizerapo/) 加载。
包含两条互相独立的管线：一条用于桌面／房间立体声音箱，一条用于车载音响。

| 校准前 | 校准后 |
| --- | --- |
| ![校准前](校准前.png) | ![校准后](校准后.jpg) |

## 原理背景

音箱的消声室响应并不是最终到达听者耳边的响应。大约 200–300 Hz 以下由房间模态主导：
驻波在某些频率叠加出几个 dB，在某些频率相互抵消，而且这个分布随位置改变。更高的频段
则由边界反射和音箱自身的指向性塑形——影响温和一些，但同样可测。车厢是这一切的极端情况：
容积小、界面硬、单元离轴且左右距离不等。

由此有三点决定了本工具的做法：

- **一次测量只描述空间中的一个点。** 在头部周围取多个话筒位置做平均，得到的响应才代表
  "聆听"而不是代表某一个点。平均在能量（功率）域进行，而不是直接对 dB 取平均——前者才
  对应声功率相加。
- **不是每个凹陷都该被填平。** 模态抵消只属于声场中的那一个位置：滤波器对整个空间生效，
  补偿会让没有零点的位置过冲、对零点本身几乎不起作用，同时还吃掉功放和单元的余量。
  反之，若一个凹陷在所有测量位置上都稳定出现，它更可能是音箱本身的性质，可以校正。
  本工具用各位置之间的离散度来区分二者，并据此限制提升量。
- **目标曲线不是一条直线。** 听感中性的房间内稳态响应带有轻微的低频抬升和高频缓降。房间管线
  采用 Harman 近场类目标：105 Hz 处 +3 dB 的 low shelf，1 kHz 以上每倍频程 −0.5 dB。

上面的 shelf 数值与高频斜率只是本次校准采用的版本，不是公开发表的标准曲线：其形态沿用了
聆听位偏好研究的一般结论，而具体数值是为本工具实际校准的桌面近场监听音箱定下的。如果你校准
的是别的音箱、别的场景——距离更远的书架箱、落地箱、家庭影院——请换成适合该场景的目标曲线。
曲线定义在唯一一处：`eq_dsp/correction.py` 里的 `harman_nearfield_target`（并由 `eq_common.py`
统一再导出），`eq_make.py` 使用它，替换只需改这里。`eq_make.py` 里的低频提升上限同样反映的是一只
3.5 英寸小单元的能力极限，不是一条通用规则。

校正以**最小相位**滤波器实现，因此群延迟很低，也不会引入预振铃。

## 环境要求

```
pip install numpy matplotlib
```

测量用 REW，回放端用 Equalizer APO。

## 房间 EQ

### 1. 测量

在 APO 处于 bypass 的状态下，用 REW 在聆听位周围的多个话筒位置分别扫频左右声道。
每条扫频导出为 `.txt` 放进 `原始数据/`，左声道文件名以 `L ` 开头，右声道以 `R ` 开头。

管线只认一种导出格式——REW 默认设置：原始分辨率（「使用测量结果原始分辨率」）、
无平滑。倍频程（ppo）导出一律拒收：逐倍频程重采样是管线自己的工作，只做一次、
结果确定，不交给导出对话框代劳。

### 2. 生成

```
python eq_make.py
```

常用可选参数：

```
python eq_make.py --data-dir 批次目录 --out-dir 输出目录
python eq_make.py --spread-ref 宽位置参考批目录   # 跨批次复用位置离散度先验
python eq_make.py --no-sum                        # 跳过 L+R 干涉否决检查
```

输出位于 `output/`：

| 文件 | 用途 |
| --- | --- |
| `room_eq_48000Hz.wav`、`room_eq_44100Hz.wav` | 立体声最小相位 FIR 卷积核（131072 tap），推荐使用 |
| `left_eq.txt`、`right_eq.txt` | GraphicEQ 文本，供无法使用卷积的场景 |
| `15…19_*.png` | 校准前后预测响应、相对目标的残差、以及提升上限曲线 |
| `20…21_*.png` | L+R 合成响应诊断图——仅当存在 `L+R合成数据/` 时（见下） |

在写入前，管线还会运行一层仅做削减的显式左右平衡层（`lr_balance_trim`，1/3 倍频程平滑、
40 Hz–6 kHz 内上限 6 dB），防止单侧撞到提升上限时把声像拉偏。`.wav` 生成后会立刻读回
核对幅频响应（>1.0 dB 告警、>3.0 dB 拒写）。

### 3. 应用

在 Equalizer APO 的配置里加一行：

```
Convolution: E:\…\output\room_eq_48000Hz.wav
```

卷积核的采样率必须与播放设备的采样率一致，否则 APO 无法加载——这也是同时生成两个版本的原因。

输出不写 `Preamp:` 行。整体增益与余量交由使用者自行决定；脚本会打印本次施加的最大提升量，
方便据此选择衰减值。

### 4. 可选：检查两只音箱合起来是什么样

以上步骤是把**每只**音箱各自校平，而这对"两只一起"的合成响应一无所知。两条声道可以各自
都测得很平，却在听音位上互相抵消——因为抵消与否取决于两条路径到达时的**相对相位**，
而分声道的幅度滤波器控制不了它。往这种零点里提增益，只会白烧功放余量和单元冲程。

要看到它，就在同样的头位、同样的电平、同样的 90° 麦克风朝向下，测一组**两声一起放**的
数据，按与其他批次完全相同的规矩导出到 `L+R合成数据/`：

```
L+R合成数据/
  L+R 90-1 ….txt
  L+R 90-2 ….txt
  ...
```

```
python eq_sum_check.py
```

脚本会报告 `sum_gain`——实测 L+R 响应减去两声道的非相干功率和。参考点：两声全同相相加读
**+3 dB**，随机相对相位读 **0 dB**，互相抵消则明显为负。脚本还会自检这组 L+R 扫频是否与
单声道扫频用了相同的每声道电平（2–8 kHz 的 sum gain 必须落在 0 dB 附近），对不上就**拒绝**
下结论。

该目录存在时，`eq_make.py` 会自动消费此结论：250 Hz 以下凡是实测互相抵消之处**禁止提升**
（削减从不受限）。目录不存在时管线行为与从前完全一致。

## 车载 EQ

车机施加的是一条左右共享的曲线，而非分声道校正，因此这条管线把所有测量一起平均。
把同一车型的扫频放进以车型命名的目录：

```
MyCar/
  L+R MyCar-1.txt
  L+R MyCar-2.txt
  ...
```

```
python car_eq.py --car MyCar                # → output/MyCar_shared_eq.txt
python car_eq.py --car MyCar --slug mycar   # 自定义输出文件名前缀
python car_eq.py --car MyCar --n 4          # 只使用前 4 个文件
python car_eq.py --car MyCar --bass-trim 0  # 关闭低频偏好修剪（默认 -5 dB @ 75 Hz）
```

这里的目标是 Audiofrog 官方车内曲线（随仓库附带 audiofrog_target_curve.csv，缺失时退回内置近似），输出写在固定的 127 个整数频点上，以兼容 wavelet 型车机。目标曲线叠加了一层个人偏好修剪：低频 −5 dB 搁架（75 Hz 拐点），`--bass-trim` / `--bass-trim-fc` 可调、`--bass-trim 0` 关闭。
车型目录建议加入 `.gitignore`。

## 许可证

[MIT](LICENSE) © 2026 BryleXia
