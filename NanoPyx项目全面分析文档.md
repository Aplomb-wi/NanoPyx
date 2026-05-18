# NanoPyx 项目全面分析文档

> 版本: v2.1.2 | 许可证: CC-BY v4.0 | 作者: Henriques Laboratory
> 发布论文: Nature Methods (DOI: 10.1038/s41592-024-02562-6)

---

## 一、项目概览

### 1.1 什么是 NanoPyx

NanoPyx 是一个专注于**光学显微镜**和**超分辨成像**数据分析的 Python 库，是 Java 库 [NanoJ](https://github.com/HenriquesLab/NanoJ-Core) 的 Python 继任者。其核心特点是内建了 **Liquid Engine** —— 一个运行时自适应计算后端选择引擎，能根据当前硬件环境自动在 OpenCL GPU、多线程 Cython、单线程 Cython、Numba JIT 等多种后端中选取最优实现。

### 1.2 核心能力

| 类别 | 方法 | 说明 |
|------|------|------|
| 超分辨重建 | SRRF | 经典 Super-Resolution Radial Fluctuations |
| | eSRRF | 增强版 SRRF，支持多种时间相关性模式 |
| | eSRRF3D | 三维超分辨重建 |
| 图像配准 | 漂移校正 (Drift Alignment) | 2D/3D 时间序列漂移估计与校正 |
| | 通道配准 (Channel Registration) | 多通道弹性配准 |
| 图像恢复 | 非局部均值去噪 (NLM Denoising) | 三种 NLM 变体 |
| 质量评估 | Error Map (SQUIRREL) | 误差图 + RSE/RSP 指标 |
| | FRC | 傅里叶环相关分辨率估计 |
| | Decorrelation Analysis | 去相关分析分辨率估计 |
| 参数优化 | Parameter Sweep | eSRRF 参数网格搜索 + QnR 评分 |

### 1.3 技术栈

- **语言**: Python 3.10-3.13 + Cython (.pyx) + OpenCL (.cl) + C 头文件
- **计算引擎**: [Liquid Engine](https://github.com/HenriquesLab/LiquidEngine) (外部依赖)
- **构建系统**: setuptools + Cython + cibuildwheel
- **GPU 支持**: OpenCL (PyOpenCL) / CUDA (CuPy, 可选)
- **分发方式**: PyPI wheel (Linux x86_64, macOS ARM64, Windows AMD64) + Docker + napari 插件

---

## 二、项目结构

```
NanoPyx/
├── src/
│   ├── nanopyx/                    # 主源码包
│   │   ├── __init__.py             # 包入口，导出全部公共 API
│   │   ├── __liquid_engine__.py    # Liquid Engine 导入
│   │   ├── __agent__.py            # Agent (运行时后端选择器)
│   │   ├── __opencl__.py           # OpenCL 设备检测与信息
│   │   ├── __njit__.py             # Numba JIT 可用性检测
│   │   ├── __cuda__.py             # CUDA 可用性检测
│   │   ├── __dask__.py             # Dask 可用性检测
│   │   ├── __transonic__.py        # Transonic 可用性检测
│   │   │
│   │   ├── core/                   # 核心计算模块
│   │   │   ├── transform/          # 图像变换 (插值、卷积、径向度等)
│   │   │   ├── analysis/           # 分析算法 (FRC、CCM、漂移、配准)
│   │   │   ├── generate/           # 测试数据生成 (珠、噪声、粒子场)
│   │   │   ├── io/                 # I/O 工具 (下载、TIFF 加载)
│   │   │   ├── utils/              # 工具函数 (基准测试、定时)
│   │   │   └── templates/          # Liquid Engine 模板文件
│   │   │
│   │   ├── methods/                # 高级方法工作流
│   │   │   ├── srrf/               # SRRF 超分辨
│   │   │   ├── esrrf/              # eSRRF 超分辨 + 参数扫描
│   │   │   ├── esrrf_3d/           # 3D eSRRF
│   │   │   ├── drift_alignment/    # 漂移校正
│   │   │   ├── channel_registration/ # 通道配准
│   │   │   ├── restoration/        # 图像去噪
│   │   │   ├── squirrel/           # 质量评估指标
│   │   │   └── workflow.py         # Workflow 基类
│   │   │
│   │   ├── data/                   # 示例数据管理
│   │   │   ├── download.py         # ExampleDataManager
│   │   │   └── examples/           # 示例数据元信息 + 缩略图
│   │   │
│   │   └── cli/                    # 命令行接口
│   │       ├── superresolution.py  # SRRF / eSRRF CLI
│   │       ├── registration.py     # 配准 CLI
│   │       ├── restoration.py      # 去噪 CLI
│   │       └── metrics.py          # 指标 CLI
│   │
│   ├── mako_templates/             # Mako 模板 (构建时代码生成)
│   ├── scripts/                    # 辅助脚本
│   │   ├── c2cl.py                 # C → OpenCL kernel 转换
│   │   ├── pyx2pxd.py              # .pyx → .pxd 自动生成
│   │   └── __tools__.py            # tag2tag 代码生成器
│   └── notebookchef/               # Notebook 编译器
│
├── tests/                          # 测试套件 (pytest)
├── notebooks/                      # Codeless Jupyter Notebooks
│   └── workshops/                  # 研讨会 Notebook
├── .github/workflows/              # 11 个 CI/CD 工作流
├── .docker/                        # Docker 构建辅助
├── build_tools/                    # 构建工具 (OpenMP 源码编译脚本)
│
├── setup.py                        # Cython 扩展构建 (v2.1.2)
├── pyproject.toml                  # 项目元数据 + 构建配置
├── noxfile.py                      # Nox 自动化会话
├── Dockerfile                      # Docker 容器定义
├── runBuildTools.py                # 开发者构建工具菜单 (19 项)
├── runDockerTools.py               # Docker 操作菜单 (7 项)
└── runNoxTools.py                  # Nox 操作菜单 (9 项)
```

---

## 三、核心架构：Liquid Engine

### 3.1 设计理念

Liquid Engine 是 NanoPyx 的计算核心（作为外部 `liquid_engine` 包引入）。其核心思想是：**同一个算法提供多种后端实现，运行时通过模糊逻辑 Agent 自动选择当前硬件上的最优后端**。

### 3.2 后端体系

每个继承 `LiquidEngine` 的类按约定实现以下方法名：

| 方法名后缀 | 后端 | 说明 |
|------------|------|------|
| `_run_opencl` | OpenCL GPU | 通过 PyOpenCL 执行 `.cl` 内核 |
| `_run_threaded` | 多线程 Cython | 使用 Cython `prange` 并行 |
| `_run_threaded_static` | 静态调度 | `prange(schedule='static')` |
| `_run_threaded_dynamic` | 动态调度 | `prange(schedule='dynamic')` |
| `_run_threaded_guided` | 引导调度 | `prange(schedule='guided')` |
| `_run_unthreaded` | 单线程 Cython | 串行执行，无 prange |
| `_run_python` | 纯 Python | 回退实现 (部分模块) |
| `_run_njit` | Numba JIT | `@njit` 加速 (模板/部分工具) |

此外 `convolution.py` 还额外支持 CUDA (CuPy)、Dask、Transonic 后端。

### 3.3 Agent 运行时选择

`Agent` 类（`from liquid_engine import Agent`）负责：
1. **基准测试** (`benchmark`): 对所有可用后端进行计时
2. **模糊逻辑选择** (`get_run_type`): 根据历史性能数据选择最优后端
3. **信息反馈** (`_inform`): 记录本次运行的后端和耗时，更新选择策略

### 3.4 Liquid Engine 类注册表

项目中共有 **29 个** `LiquidEngine` 子类：

| 类名 | 模块 | 可用后端 |
|------|------|----------|
| `ShiftAndMagnify` (4种插值) | `_le_interpolation_*.pyx` × 4 | OpenCL, Threaded, Unthreaded |
| `ShiftScaleRotate` (4种插值) | `_le_interpolation_*.pyx` × 4 | OpenCL, Threaded, Unthreaded |
| `PolarTransform` (4种插值) | `_le_interpolation_*.pyx` × 4 | OpenCL, Threaded, Unthreaded |
| `eSRRF` | `_le_esrrf.pyx` | OpenCL, Threaded, Unthreaded |
| `eSRRF` (new) | `_le_esrrf_new.pyx` | OpenCL, Threaded, Unthreaded |
| `eSRRF3D` | `_le_esrrf3d.pyx` | Threaded, Unthreaded |
| `Radiality` | `_le_radiality.pyx` | OpenCL, Threaded, Unthreaded |
| `RadialGradientConvergence` | `_le_radial_gradient_convergence.pyx` | OpenCL, Threaded, Unthreaded |
| `GradientRobertsCross` | `_le_roberts_cross_gradients.pyx` | OpenCL, Threaded, Unthreaded |
| `GradientTwoPoint` | `_le_gradient_two_point.pyx` | OpenCL, Threaded, Unthreaded |
| `Convolution` | `_le_convolution.pyx` | OpenCL, Threaded, Unthreaded |
| `NLMDenoising` (3种变体) | `_le_*nlm_denoising.pyx` × 3 | OpenCL, Threaded, Unthreaded, Python |
| `DriftEstimator` | `_le_drift_calculator.pyx` | Threaded, Unthreaded |
| `ChannelRegistrationEstimator` | `_le_channel_registration.pyx` | Threaded, Unthreaded |
| `MandelbrotBenchmark` | `_le_mandelbrot_benchmark.pyx` | OpenCL, Threaded (全部调度), Unthreaded, Python, Numba |
| `DUMMY` | `_le_DUMMY.pyx` | OpenCL, Threaded (全部调度), Unthreaded |

### 3.5 Workflow 管道

`Workflow` 类支持将多个分析步骤串联成管道：
- 每步是一个 `(函数, 参数, 关键字参数)` 元组
- 支持 `"PREV_RETURN_VALUE_N_M"` 占位符引用前序步骤输出
- 每步自动通过 Agent 选择最优后端
- 支持 `_force_run_type` 强制指定后端

---

## 四、方法详解

### 4.1 SRRF (Super-Resolution Radial Fluctuations)

**原理**: 对时间序列图像逐帧进行 Catmull-Rom 插值放大，计算径向度 (Radiality) 图，然后通过时间域统计 (order 0-4) 得到超分辨图像。

**管道**: `CatmullRomShiftAndMagnify` → `Radiality` → (可选) `macro_pixel_corrector`

**关键参数**:
- `magnification`: 放大倍数 (默认 5)
- `ringRadius`: 径向环半径 (默认 0.5)
- `radialityPositivityConstraint`: 径向度正约束
- `doIntensityWeighting`: 强度加权
- `macro_pixel_correction`: 宏像素校正

### 4.2 eSRRF (Enhanced SRRF)

**原理**: SRRF 的增强版，用 Roberts Cross 梯度 + Radial Gradient Convergence (RGC) 替代传统 Radiality，支持更丰富的时间相关性计算。

**管道**: `ShiftAndMagnify` (插值) → `GradientRobertsCross` (梯度) → `RadialGradientConvergence` (RGC) → 时间相关性聚合

**关键参数**:
- `magnification`: 放大倍数 (默认 5)
- `radius`: 环半径 (默认 1.5)
- `sensitivity`: 灵敏度 (默认 1)
- `temporal_correlation`: 时间相关性模式 (`"AVG"` / `"VAR"` / `"TAC2"`)
- `frames_per_timepoint`: 每时间点帧数 (0 = 全部)
- `use_fht`: 是否使用 Fourier (FHT) 插值
- `pad_edges`: 边缘填充

**参数扫描** (`run_esrrf_parameter_sweep`):
在 sensitivity × radius 网格上搜索最优参数组合。使用 Error Map (RSP) + FRC/Decorr 指标计算 QnR 综合评分。

### 4.3 eSRRF3D

**3D 扩展**: 输入为 4D 数组 (t, z, y, x)，支持各向异性 PSF 建模。

**额外参数**:
- `magnification_z`: Z 方向放大倍数
- `PSF_ratio`: Z/XY PSF 形状比 (默认 2.8)
- `voxel_ratio`: XY/Z 体素大小比 (默认 4.0)

### 4.4 漂移校正 (Drift Alignment)

**原理**: 基于互相关映射 (CCM) 估计帧间漂移。

**功能**:
- `estimate_drift_alignment`: 估计漂移 + (可选) 应用校正
- `apply_drift_alignment`: 应用已保存的漂移表

**特性**:
- 支持首帧参考 / 前帧参考
- 时间平均降噪
- 最大漂移约束
- ROI 区域选择
- 3D 漂移校正 (XY + Z 分量)
- 漂移表导出 (.npy / .csv)

### 4.5 通道配准 (Channel Registration)

**原理**: 分块互相关 + 高斯插值生成逐像素平移掩膜。

**功能**:
- `estimate_channel_registration`: 估计 + (可选) 应用通道配准
- `apply_channel_registration`: 应用已保存的平移掩膜

**参数**:
- `ref_channel`: 参考通道索引
- `max_shift`: 最大预期偏移
- `blocks_per_axis`: 每轴分块数
- `min_similarity`: 最小相似度阈值

### 4.6 非局部均值去噪 (NLM Denoising)

三种 NLM 变体 (均继承 `LiquidEngine`):
- **主变体**: 积分图像加速
- **Patch 变体**: 基于块的距离计算
- **Pixel 变体**: 像素级实现

**参数**: `patch_size` (默认 7), `patch_distance` (默认 11), `h` (平滑参数), `sigma` (噪声标准差)

### 4.7 质量评估 (SQUIRREL)

**Error Map** (`calculate_error_map`):
- 输入: 参考图像 + 超分辨图像
- 优化 sigma/alpha/beta 使模糊后的 SR 图像最佳匹配参考图像
- 输出: Error Map, RSE (根平方误差), RSP (根平方 Pearson 相关)

**FRC** (`calculate_frc`):
- 傅里叶环相关分辨率估计 (FIRE Number)
- 支持 Tukey 窗、1/7 阈值曲线

**Decorrelation Analysis** (`calculate_decorr_analysis`):
- 基于图像去相关的分辨率估计
- 多尺度高通滤波 + 圆形掩膜

---

## 五、插值与变换模块

### 5.1 插值方法

每种插值方法都实现了 `ShiftAndMagnify`、`ShiftScaleRotate` 和 (部分) `PolarTransform`：

| 方法 | 核心函数 | 特点 |
|------|----------|------|
| Bicubic | 三次多项式 | 高质量，计算中等 |
| Catmull-Rom | Catmull-Rom 样条 | SRRF 默认插值 |
| Lanczos | sinc 函数窗口 | 高质量，计算较重 |
| Nearest-Neighbor | 最近邻 | 最快，无插值平滑 |

### 5.2 Fourier (FHT) 插值

`fht_space_interpolation`: 频域上采样 (零填充 FFT)，支持 2D 和 3D。大图像自动切换到分块 (tiled) 模式以节省内存。

### 5.3 梯度计算

| 方法 | 文件 | 说明 |
|------|------|------|
| Roberts Cross | `_le_roberts_cross_gradients.pyx` | eSRRF 默认梯度 |
| Two-Point | `_le_gradient_two_point.pyx` | 简单差分梯度 |

### 5.4 卷积

`_le_convolution.pyx`: 2D 图像卷积，OpenCL + Threaded + Unthreaded。
`convolution.py` 额外提供 Python / Numba / Transonic / Dask / CUDA 实现。

### 5.5 其他变换

| 模块 | 功能 |
|------|------|
| `mpcorrector.pyx` | 宏像素校正 |
| `blocks.pyx` | 分块/重组图像 |
| `edges.pyx` | 边缘余弦渐变 |
| `normalize.pyx` | FFT 幅度归一化 |
| `align_channels.pyx` | 双三次通道对齐 |
| `binning.py` | 2D 合并 (sum/mean/max) |
| `padding.py` | 零填充 |

---

## 六、分析与评估模块

### 6.1 互相关映射 (CCM)

`ccm.pyx`: FFT 互相关映射计算，支持首帧/前帧参考。用于漂移估计和通道配准。

### 6.2 Pearson 相关

`pearson_correlation.pyx`: 标准 Pearson 相关 + 带像素偏移的 PPCC 计算。

### 6.3 FRC (Fourier Ring Correlation)

`frc.pyx`: FIRE 计算器。Tukey 窗 → FFT → 环相关 → 1/7 阈值交叉 → FIRE Number。

### 6.4 Decorrelation 分析

`decorr.pyx`: 多尺度去相关分析。FFT → 高通滤波 → 圆形掩膜 → 相关计算 → 分辨率估计。

### 6.5 RCC (Relative Cross-Correlation)

`rcc.py`: 成对帧间漂移估计 + 伪逆最小二乘优化。

### 6.6 Shift 估计

`estimate_shift.py`: `GetMaxOptimizer` — Nelder-Mead + Catmull-Rom 亚像素峰值定位。

---

## 七、构建系统

### 7.1 构建流程

```
setup.py → collect_extensions()
  ├── 1. 编译 Mako 模板 → 生成 .py 源码
  ├── 2. 扫描 .pyx 和标记 # nanopyx-cythonize: True 的 .py 文件
  ├── 3. 解析 C 头文件引用 → 收集额外 C 源文件
  ├── 4. cythonize() → 编译 Cython 扩展
  └── 5. setuptools.setup() → 构建扩展模块
```

### 7.2 平台适配

| 平台 | 编译参数 | 特殊处理 |
|------|----------|----------|
| Windows | `/openmp` | x64 架构检测 |
| macOS | `-O3 -ffast-math -Xclang -fopenmp` | Homebrew/Xcode 检测 + OpenMP 源码编译 |
| Linux | `-O3 -fopenmp` | manylinux 环境检测，适配 cibuildwheel |

### 7.3 代码生成工具

| 工具 | 功能 |
|------|------|
| `pyx2pxd.py` | 从 `.pyx` 自动生成 `.pxd` 声明文件 |
| `c2cl.py` | C 代码 → OpenCL kernel 自动转换 |
| `tag2tag.py` | 基于标记的代码生成 |
| Mako 模板 | 构建时从模板渲染 Python 源码 |

---

## 八、测试体系

### 8.1 测试文件 (tests/)

| 测试文件 | 覆盖范围 |
|----------|----------|
| `test_srrf.py` | SRRF 超分辨 |
| `test_esrrf.py` | eSRRF 超分辨 |
| `test_esrrf3d.py` | 3D eSRRF |
| `test_drift_alignment.py` | 漂移校正 |
| `test_drift_alignment_3d.py` | 3D 漂移校正 |
| `test_channel_registration.py` | 通道配准 |
| `test_binning.py` | 图像合并 |
| `test_conv2d.py` | 2D 卷积 |
| `test_decorr_analysis.py` | 去相关分析 |
| `test_error_map.py` | Error Map |
| `test_noise.py` | 噪声生成 |
| `test_io.py` | I/O 操作 |
| `test_rcc.py` | RCC 算法 |
| `test_benchmarking.py` | 基准测试框架 |
| `test_workflow.py` | Workflow 管道 |
| `test_parameter_sweep.py` | 参数扫描 |
| `test_transforms.py` / `test_transforms_2.py` | 图像变换 |
| `test_temporal_correlations.py` | 时间相关性 |
| `test_mandelbrot.py` | Mandelbrot 基准 |
| `test_beads_generation.py` | 测试数据生成 |
| `test_simulate_particle_field.py` | 粒子场模拟 |
| `test_simulate_photoswitching_tracks.py` | 光切换轨迹模拟 |
| `test_data_downloader.py` / `test_example_data_download.py` | 示例数据下载 |
| `test_package_level_calls.py` | 包级别 API 调用 |
| `test_timeit.py` | 定时工具 |

### 8.2 测试配置

- **框架**: pytest + pytest-cov + pytest-timeout
- **超时**: 6001 秒
- **覆盖率**: Cython 覆盖率支持 (`Cython.Coverage` 插件)
- **并行**: 支持 `pytest-xdist` (CI 中通常 `-n 0` 串行)
- **doctest**: 启用 doctest 模块测试

---

## 九、CI/CD 工作流

### 9.1 自动触发

| 工作流 | 触发条件 | 说明 |
|--------|----------|------|
| `nanopyx_oncall_mechanic.yml` | push/PR 到 main (src/tests/setup.py 等变更) | 快速测试 (Ubuntu Docker) |
| `nanopyx_night_mechanic.yml` | 每日 23:00 UTC | 全平台构建 + 测试 + 覆盖率上报 |
| `build_deploy_docs.yml` | release published | 文档构建 + GitHub Pages 部署 |

### 9.2 手动触发

| 工作流 | 说明 |
|--------|------|
| `nanopyx_oncall_all_os.yml` | 三平台快速测试 |
| `buildtest_mac_arm_wheels.yml` | macOS ARM64 wheel 构建 |
| `buildtest_manylinux_wheels.yml` | Linux x86_64 wheel 构建 |
| `buildtest_windows_x86.yml` | Windows x86_64 wheel 构建 |
| `build_test_deploy_all_wheels.yml` | 全平台构建 + PyPI 发布 |
| `build_wheels.yml` | 全平台构建 (不发布) |
| `nanopyx_ubuntu_testing.yml` | Ubuntu Python 3.11 专项测试 |
| `generate_gource.yml` | Gource 可视化视频生成 |

### 9.3 构建目标

| 平台 | 架构 | Python 版本 |
|------|------|-------------|
| Linux | x86_64 (manylinux_2_28) | 3.10-3.13 |
| macOS | ARM64 | 3.10-3.13 |
| Windows | AMD64 | 3.10-3.13 |

---

## 十、完整使用流程

### 10.1 安装

**基础安装**:
```bash
pip install nanopyx
```

**带 Jupyter 支持**:
```bash
pip install nanopyx[jupyter]
```

**全部可选依赖**:
```bash
pip install nanopyx[all]
```

**CUDA 支持** (按 CUDA 版本安装):
```bash
pip install cupy-cuda12x    # CUDA 12.x
pip install cupy-cuda11x    # CUDA 11.x
```

**从源码安装 (开发者)**:
```bash
git clone https://github.com/HenriquesLab/NanoPyx.git
cd NanoPyx
pip install -e '.[all]'
```

**macOS 源码编译前置**:
```bash
brew install gcc llvm libomp
```

### 10.2 Docker 使用

**启动 JupyterLab**:
```bash
docker run --name nanopyx1 -p 8888:8888 henriqueslab/nanopyx:latest
```

**挂载本地目录**:
```bash
docker run --rm --name nanopyx1 -p 8888:8888 -v /path/to/nanopyx:/nanopyx henriqueslab/nanopyx:latest
```

**交互式工具** (运行 `python runDockerTools.py`):
1. 构建 Docker 镜像
2. 启动 JupyterLab
3. 启动 Bash
4. 启动/停止/删除容器

### 10.3 Python API 使用

#### 10.3.1 eSRRF 超分辨重建

```python
import nanopyx
import numpy as np
from nanopyx.data.download import ExampleDataManager

# 下载示例数据
dm = ExampleDataManager()
images = dm.get_ZipTiffIterator("SMLMS2013_HDTubulinAlexa647")

# 运行 eSRRF
sr_image = nanopyx.eSRRF(
    images,
    magnification=5,
    radius=1.5,
    sensitivity=1,
    temporal_correlation="AVG",
    frames_per_timepoint=0,  # 0 = 使用全部帧
    run_type="auto"          # 自动选择最优后端
)

# 强制使用 OpenCL 后端
sr_image_ocl = nanopyx.eSRRF(
    images, magnification=5, radius=1.5,
    temporal_correlation="AVG",
    run_type="opencl"
)
```

#### 10.3.2 SRRF 超分辨重建

```python
sr_image = nanopyx.SRRF(
    images,
    magnification=5,
    ringRadius=0.5,
    radialityPositivityConstraint=True,
    doIntensityWeighting=True,
    run_type="auto"
)
```

#### 10.3.3 eSRRF3D 三维超分辨

```python
# 输入形状: (t, z, y, x)
sr_3d = nanopyx.eSRRF3D(
    images_3d,
    magnification_xy=2,
    magnification_z=2,
    radius=1.5,
    PSF_ratio=2.8,
    voxel_ratio=4.0,
    run_type="auto"
)
```

#### 10.3.4 漂移校正

```python
# 估计 + 应用漂移校正
corrected = nanopyx.estimate_drift_alignment(
    images,
    ref_option="first_frame",  # 或 "previous_frame"
    max_expected_drift=10,
    time_averaging=1,
    apply=True
)

# 仅估计漂移 (返回漂移表)
drift_table = nanopyx.estimate_drift_alignment(images, apply=False)

# 应用已保存的漂移表
corrected = nanopyx.apply_drift_alignment(images, "drift_table.npy")
```

#### 10.3.5 通道配准

```python
# 估计 + 应用通道配准
registered = nanopyx.estimate_channel_registration(
    multi_channel_images,  # 形状: (channel, y, x)
    ref_channel=0,
    max_shift=10,
    blocks_per_axis=3,
    min_similarity=0.5,
    apply=True
)

# 应用已保存的平移掩膜
registered = nanopyx.apply_channel_registration(images, translation_masks)
```

#### 10.3.6 非局部均值去噪

```python
denoised = nanopyx.non_local_means_denoising(
    noisy_image,
    patch_size=7,
    patch_distance=11,
    h=0.1,
    sigma=0.0,
    run_type="auto"
)
```

#### 10.3.7 质量评估

```python
# Error Map (SQUIRREL)
error_map, rse, rsp = nanopyx.calculate_error_map(
    reference_image,
    sr_image
)

# FRC 分辨率
fire_number = nanopyx.calculate_frc(
    frame_1, frame_2,
    pixel_size=100,  # nm
    units="nm"
)

# Decorrelation 分析
resolution = nanopyx.calculate_decorr_analysis(
    image,
    pixel_size=100,
    units="nm"
)
```

#### 10.3.8 eSRRF 参数扫描

```python
# 网格搜索最优参数
optimal_sens, optimal_radius = nanopyx.run_esrrf_parameter_sweep(
    images,
    sensitivities=[0.5, 1.0, 1.5, 2.0],
    radii=[0.5, 1.0, 1.5, 2.0],
    magnification=5,
    temporal_correlation="AVG",
    quality_metric="frc"  # 或 "decorr"
)

# 使用最优参数运行 eSRRF
sr_best = nanopyx.eSRRF(
    images,
    magnification=5,
    radius=optimal_radius,
    sensitivity=optimal_sens,
    temporal_correlation="AVG"
)
```

### 10.4 Workflow 管道

```python
from nanopyx.methods.workflow import Workflow
from nanopyx.core.transform._le_interpolation_catmull_rom import ShiftAndMagnify
from nanopyx.core.transform._le_nlm_denoising import NLMDenoising

# 构建多步管道
workflow = Workflow(
    # 第 1 步: 去噪
    (NLMDenoising(), (images,), {"h": 0.1}),
    # 第 2 步: 放大 (引用第 0 步返回值)
    (ShiftAndMagnify(), ("PREV_RETURN_VALUE_0_0", 0, 0, 5, 5), {}),
)

result = workflow.calculate()
```

### 10.5 命令行使用

```bash
# SRRF 超分辨
linkinpy-SuperResolution-SRRF input.tiff output.tiff --magnification 5 --ringRadius 0.5

# eSRRF 超分辨
linkinpy-SuperResolution-eSRRF input.tiff output.tiff --magnification 5 --radius 1.5 --sensitivity 1

# 去噪
linkinpy-Restoration-NLMDenoising input.tiff output.tiff --patch_size 7 --h 0.1

# 漂移校正估计
linkinpy-Registration-EstimateDriftAlignment input.tiff output.tiff --ref_option first_frame

# 通道配准估计
linkinpy-Registration-EstimateChannelRegistration input.tiff output.tiff --ref_channel 0

# Error Map
linkinpy-Metrics-CalculateErrorMap reference.tiff sr.tiff output.tiff

# FRC
linkinpy-Metrics-CalculateFRC frame1.tiff frame2.tiff --pixel_size 100 --units nm

# Decorrelation 分析
linkinpy-Metrics-ImageDecorrelationAnalysis input.tiff --pixel_size 100 --units nm
```

### 10.6 Jupyter Notebook 使用

项目提供 **11 个 Codeless Notebook**，内置 ipywidgets GUI：

| Notebook | 功能 |
|----------|------|
| `NonLocalMeansDenoising.ipynb` | NLM 去噪 |
| `ChannelRegistration.ipynb` | 通道配准 |
| `DriftCorrection.ipynb` | 漂移校正 |
| `SRMetrics.ipynb` | 质量指标 |
| `SRRFandQC.ipynb` | SRRF + QC |
| `eSRRFandQC.ipynb` | eSRRF + QC |
| `ParamSweepandeSRRF.ipynb` | 参数扫描 + eSRRF |
| `ExampleDataSRRFandQC.ipynb` | 示例数据 + SRRF + QC |
| `LiquidEngineBenchmarking.ipynb` | LE 基准测试 |
| `LiquidEngineImplementationExample.ipynb` | LE 自定义实现教程 |

**在 Google Colab 使用**: 每个笔记本均有 Colab 链接，一键在云端运行。

### 10.7 napari 插件

```bash
pip install napari-nanopyx
```

在 napari 中直接使用 NanoPyx 的所有功能，无需编程。

---

## 十一、自定义 Liquid Engine 实现

### 11.1 简单模板 (纯 Python + Numba)

```python
from liquid_engine import LiquidEngine
from numba import njit, prange
import numpy as np

@njit(cache=True, parallel=True)
def njit_template(image):
    out = np.empty_like(image)
    for i in prange(image.shape[0]):
        for j in range(image.shape[1]):
            out[i, j] = image[i, j] * 2
    return out

class MyMethod(LiquidEngine):
    def __init__(self):
        self._run_njit = njit_template

    def _run_python(self, image):
        return image * 2
```

### 11.2 高级模板 (Cython + OpenCL)

参考 `src/nanopyx/core/templates/_le_template_advanced.pyx`，实现:
- `_run_unthreaded`: 单线程 Cython
- `_run_threaded`: 多线程 Cython (prange)
- `_run_opencl`: OpenCL GPU 内核

---

## 十二、开发者工具

### 12.1 runBuildTools.py (19 项菜单)

| 编号 | 功能 |
|------|------|
| 1 | 编译 Cython 扩展 |
| 2 | 生成 .pxd 文件 |
| 3 | C → CL 转换 |
| 4 | tag2tag 代码生成 |
| 5 | 清理编译产物 |
| 6 | 运行 pytest |
| 7 | 清理 Notebook 输出 |
| 8 | 生成 requirements.txt |
| 9 | 更新 .gitignore |
| 10 | 生成 API 文档 |
| 11 | 开发模式安装 |
| 12 | 构建 wheel |
| 13 | 构建到 wheelhouse |
| 14 | 构建二进制分发包 |
| 15 | 构建源码分发包 |
| 16 | 安装 cython-lint |
| 17 | 运行 cython-lint |
| 18 | 虚拟环境管理 |
| 19 | 加速度测试 (Mandelbrot 基准) |

### 12.2 runNoxTools.py (9 项菜单)

| 编号 | 功能 |
|------|------|
| 1 | 列出 nox 会话 |
| 2 | 测试源码 (test_source) |
| 3 | 构建 wheel + sdist |
| 4 | 测试 wheel |
| 5 | 完整构建测试周期 |
| 6 | 测试 TestPyPI |
| 7 | 测试 PyPI |
| 8 | 生成文档 |
| 9 | 运行 lint |

### 12.3 Nox 会话

| 会话 | Python 版本 | 说明 |
|------|-------------|------|
| `test_source` | 3.10-3.13 | 编辑模式安装 + pytest |
| `build_wheel` | 3.10-3.13 | 构建 wheel + 平台修复 |
| `build_sdist` | 3.10 | 构建源码分发包 |
| `clear_wheelhouse` | 3.10 | 清理 wheelhouse |
| `test_wheel` | 3.10-3.13 | 安装 wheel + pytest |
| `test_testpypi` | 3.10-3.13 | TestPyPI 安装测试 |
| `test_pypi` | 3.10-3.13 | PyPI 安装测试 |
| `generate_docs` | 3.10 | pdoc 文档生成 |

---

## 十三、示例数据

`ExampleDataManager` 提供 **18 个**公开显微镜数据集：

| 数据集 | 描述 |
|--------|------|
| `SMLMS2013_HDTubulinAlexa647` | SMLM 基准数据 (微管蛋白) |
| `Cell1_STORM_COS7_IC` | STORM 成像 COS7 细胞 |
| `ImmunoSynapseFormation_LifeActGFP` | 免疫突触形成 |
| `MTsGFP_EMBO_AdvMicroscopy_2018` | 微管 GFP |
| `PumpyCos7_UtrGFP` | 肌动蛋白成像 |
| `VirusMapper_*` | 病毒粒子多通道数据 |
| `SM_U2OS_Pereira_*` | 单分子 U2OS 细胞 |

下载源支持 Google Drive、OneDrive 和直接 URL。

---

## 十四、依赖关系

### 14.1 核心依赖

| 包 | 版本要求 | 用途 |
|----|----------|------|
| `liquid_engine` | 最新 | 计算引擎框架 |
| `numpy` | >=1.22 | 数组计算 |
| `scipy` | >=1.8 | 科学计算 |
| `cython` | >=3.0.0 | Cython 编译 |
| `tifffile` | >=2022.5.4 | TIFF 读写 |
| `scikit-image` | >=0.19.2 | 图像处理 |
| `pyopencl` | >=2022.3.1 | OpenCL GPU |
| `opencv-python` | >=4.7.0.68 | 图像变换 |
| `scikit-learn` | >=1.1.0 | 机器学习工具 |
| `lmfit` | >=1.1.0 | 非线性拟合 |
| `matplotlib` | >=3.5 | 可视化 |

### 14.2 可选依赖

| 组 | 包 | 用途 |
|----|-----|------|
| `jupyter` | jupyterlab, ipywidgets, stackview 等 | Notebook 交互 |
| `test` | pytest, nox, pytest-cov 等 | 测试框架 |
| `optional` | dask, dask_image, transonic | 额外计算后端 |
| `cuda` | cupy | CUDA GPU 加速 |
| `numba` | numba | Numba JIT 加速 |
| `doc` | pdoc | 文档生成 |
| `developer` | black, flake8, pyx2pxd | 开发工具 |

---

## 十五、版本历史摘要

| 版本 | 日期 | 里程碑 |
|------|------|--------|
| v0.0.1 | 2023-03-04 | 初始开发版本 |
| v0.1.0 | 2023-05-09 | 首次公开 (SRRF/eSRRF/漂移校正/通道配准/OpenCL) |
| v0.3.1 | 2024-01-24 | Mako 模板 + NLM 去噪 + transonic/cupy/dask 后端 |
| v0.6.0 | 2024-07-05 | 模糊逻辑 Agent + 3D eSRRF |
| v1.0.0 | 2025-01-07 | 首个稳定主版本 |
| v1.1.0 | 2025-04-10 | eSRRF 3D + Robert's Cross 修复 |
| v1.3.1 | 2025-10-28 | FHT 插值 + 两点梯度 + Liquid Engine 梯度类 |
| v1.3.2 | 2025-11-07 | SRRF/eSRRF pad_edges 选项 |
| v2.1.2 | 当前 | NumPy 2.x 兼容 + Python 3.13 支持 |

---

## 十六、架构总结

```
┌──────────────────────────────────────────────────────┐
│                    用户接口层                          │
│  Python API │ Jupyter Notebooks │ napari 插件 │ CLI   │
├──────────────────────────────────────────────────────┤
│                  方法工作流层                          │
│  eSRRF │ SRRF │ eSRRF3D │ Drift │ Channel │ NLM     │
│  SQUIRREL (Error Map │ FRC │ Decorr) │ ParamSweep   │
├──────────────────────────────────────────────────────┤
│                  Workflow 管道层                       │
│  Workflow 类 → 步骤串联 → PREV_RETURN_VALUE 引用      │
├──────────────────────────────────────────────────────┤
│               核心计算层 (29 个 LE 类)                  │
│  插值 │ 梯度 │ RGC │ Radiality │ 卷积 │ NLM │ CCM   │
├──────────────────────────────────────────────────────┤
│               Liquid Engine 运行时                     │
│  Agent (模糊逻辑) → benchmark → 选择最优后端            │
├──────────────────────────────────────────────────────┤
│                  硬件后端层                             │
│  OpenCL GPU │ 多线程 Cython │ 单线程 Cython │          │
│  Numba JIT │ CUDA (CuPy) │ Dask │ Transonic          │
└──────────────────────────────────────────────────────┘
```

---

## 十七、典型使用场景

### 场景 A: 完整超分辨分析流程

```
原始时间序列图像
    │
    ├─→ 漂移校正 (estimate_drift_alignment)
    │       │
    │       └─→ 校正后时间序列
    │
    ├─→ 参数扫描 (run_esrrf_parameter_sweep)
    │       │
    │       └─→ 最优 (sensitivity, radius)
    │
    ├─→ eSRRF 重建 (eSRRF)
    │       │
    │       └─→ 超分辨图像
    │
    └─→ 质量评估
            ├─→ Error Map (calculate_error_map)
            ├─→ FRC (calculate_frc)
            └─→ Decorr (calculate_decorr_analysis)
```

### 场景 B: 多通道图像配准 + 超分辨

```
多通道时间序列
    │
    ├─→ 漂移校正 (逐通道)
    │
    ├─→ 通道配准 (estimate_channel_registration)
    │
    ├─→ 去噪 (non_local_means_denoising)
    │
    └─→ eSRRF 重建 + QC
```

### 场景 C: 开发自定义 Liquid Engine 方法

```
1. 创建 .pyx 文件，继承 LiquidEngine
2. 实现 _run_unthreaded / _run_threaded / _run_opencl
3. (可选) 编写 .cl OpenCL 内核
4. (可选) 编写 C 头文件
5. 构建: python setup.py build_ext --inplace
6. 基准测试: instance.benchmark(*args)
7. 使用: instance.run(*args, run_type="auto")
```
