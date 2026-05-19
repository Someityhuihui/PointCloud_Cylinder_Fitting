# Robust Point Cloud Primitive Fitting & Weld Extraction

> 基于 **RLTS/WRLTS 鲁棒统计** 的工业点云几何基元提取引擎，从抗野值圆柱拟合出发，逐步构建完整的「点云 → 曲面基元 → 交线 → 焊缝」解析 pipeline。

---

## 1. 项目概述

本项目实现了一套**无需训练数据、纯几何驱动**的点云曲面识别系统。核心思想是：将二维的鲁棒圆拟合（RLTS / WRLTS）与三维的鲁棒主成分分析（DetMCD + Robust PCA）结合，在任意姿态、任意完整度（完整圆柱 / 半圆柱 / 局部遮挡）的点云场景中，稳定提取圆柱面参数。

在此基础上，通过**递归分割 + 欧拉分割**策略，可将复杂工业零件拆解为多个几何基元（圆柱、圆台、平面等），并进一步提取**交线**与**焊缝类型**（内凹 / 外凸），为自动化焊接质量检测提供精确的几何解析解。

### 核心优势

- **无数据依赖**：不依赖神经网络训练，直接对点云进行物理-几何求解
- **抗野值能力强**：RLTS / WRLTS 对噪声、离群点、遮挡具有天然鲁棒性
- **姿态无关**：通过 Robust PCA 自动估计轴线方向，支持任意空间姿态的圆柱
- **可扩展性强**：圆柱 → 椭圆柱 → 圆台 → 球面，统一在代数拟合框架下扩展

---

## 2. 实现结果

### 2.1 单圆柱拟合（完整 / 瘦长 / 短粗）

| 输入点云 | 识别结果（绿色为拟合圆柱） | 内点提取（圆柱与原始点云交集） |
|---------|------------------------|---------------------------|
| ![原始点云](docs/images/pipe_scene_input.png) | ![拟合结果](docs/images/pipe_scene_fitted.png) | ![内点提取](docs/images/pipe_scene_inlier.png) |

- **左**：原始工业管节点点云，包含多根相交管段与背景噪声
- **中**：算法自动识别出占据点云比例最大的圆柱面（绿色 Mesh）
- **右**：提取该圆柱面的内点集合（Inliers），作为后续焊缝分析的 ROI

### 2.2 部分圆柱面（1/2 与 1/4 圆柱）

| 半圆柱面 | 四分之一圆柱面 |
|---------|--------------|
| ![半圆柱](docs/images/half_cylinder.png) | ![四分之一圆柱](docs/images/quarter_cylinder.png) |

- 即使只有局部曲面，算法仍能通过**圆弧完整性检查**与**圆心约束优化**给出最优圆柱解释；若残差分布与完整圆柱显著偏离，则自动降级为「部分圆柱」并降低置信度。

### 2.3 复杂零件：递归分割示意

```text
原始点云
    ├── 提取最大圆柱面 C1 → 删除 C1 内点
    │       └── 求 C1 与剩余点云的交线 L1
    ├── 欧拉分割（连通域分析）→ 子点云 P2, P3
    │       ├── P2: 提取圆柱面 C2
    │       └── P3: 提取平面 S1（RANSAC 平面拟合）
    └── 终止条件：剩余最大连通域点数 < threshold
```

---

## 3. 快速开始

### 3.1 依赖

- **PCL** ≥ 1.12 (Point Cloud Library)
- **Eigen3** ≥ 3.4
- **CMake** ≥ 3.16
- **C++17** 兼容编译器 (GCC 9+ / MSVC 2019+ / Clang 12+)

```bash
# Ubuntu 22.04 示例
sudo apt-get install libpcl-dev libeigen3-dev cmake build-essential
```

### 3.2 编译

```bash
git clone <repo-url>
cd point-cloud-primitive-fitting
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### 3.3 运行

#### 单圆柱直接拟合（无分割）

```bash
./cylinder_fitter ../data/cylinder_0.pcd -m wrlts --save-both
```

#### 自动分割多圆柱场景

```bash
./cylinder_fitter ../data/seam_3_pipe_scene.pcd -s -m wrlts -d segmentation_results
```

#### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-m, --method` | 拟合方法：`rlts` / `wrlts` | `wrlts` |
| `-s, --segmentation` | 启用自动分割（多圆柱场景） | false |
| `-r, --radius_thresh` | 半径阈值 (m) | 0.05 |
| `-l, --length_thresh` | 长度阈值 (m) | 0.1 |
| `-d, --output_dir` | 分割结果输出目录 | `segmentation_results` |
| `--save-full` | 保存完整点云（含外点） | false |
| `--save-inlier` | 保存内点点云 | true |
| `--save-both` | 同时保存两者 | false |
| `--format` | 输出格式：`pcd` / `ply` | `pcd` |

### 3.4 输出文件结构

```ini
segmentation_results/
├── cylinder_0_full.pcd      # 原始点云（第0号圆柱patch）
├── cylinder_0_inlier.pcd      # 内点点云（与圆柱模型的交集，略向外延展）
├── cylinder_0.ply           # 生成的圆柱 Mesh 模型（可视化用）
├── meshes/
│   └── cylinder_0.ply       # 参数化重建的圆柱曲面
└── segmentation_summary.txt # 各基元参数汇总
```

---

## 4. 算法流程详解

### Step 1: 鲁棒主成分分析（Robust PCA）

- **DetMCD**：快速计算鲁棒均值与协方差，抵抗野值污染
- **特征值间距判据**：
   - `λ₁ ≈ λ₂ < λ₀` → 长圆柱（轴线为最大特征值方向）
   - `λ₀ ≈ λ₁ > λ₂` → 短粗管 / 圆盘（轴线为最小特征值方向）

### Step 2: 横截面圆拟合（RLTS / WRLTS）

将 3D 点云沿轴线投影到横截面平面，转化为 2D 圆拟合问题：

1. **RLTS（Repeated Least Trimmed Squares）**：

   - 随机采样最小子集 → Hyper-fit / Pratt-fit 圆估计
   - 按残差排序，选取最优 `h` 点子集重新估计
   - 迭代收敛到全局最优圆参数

2. **WRLTS（Weighted RLTS）**：

   - 在 RLTS 结果基础上计算 Bi-square 权重
   - 加权最小二乘精修圆心与半径，对高斯噪声效率更高

### Step 3: 圆柱参数整合

- **半径**：圆拟合输出的 `r`
- **轴线**：Robust PCA 输出的方向向量
- **中心**：圆心反投影到 3D + 轴线方向中点修正
- **长度**：内点沿轴线投影的极差

### Step 4: 内点提取与模型验证

```ini
残差 = |点到轴线距离 - 半径|
内点 = { 残差 < threshold 且 |轴向投影| < 长度/2 + ε }
```

- 若内点比例 < 15% 或残差标准差过大 → **拒绝该圆柱假设**（防止平面被拟合为退化圆柱）

### Step 5: 递归分割（Recursive Segmentation）

```cpp
function recursiveSegment(cloud):
    primitive = fitBestPrimitive(cloud)  // 圆柱 / 平面 / 圆台候选
    if primitive.confidence < threshold:
        return  // 终止：剩余为噪声或无法解释的曲面

    inliers = extractInliers(cloud, primitive)
    remaining = cloud - inliers
    components = euclideanClustering(remaining, tolerance)  // 欧拉分割

    for each comp in components:
        recursiveSegment(comp)
```

### Step 6: 交线提取与焊缝分类

- **交线**：两曲面 `S₁, S₂` 的隐式方程联立，数值迭代求交
- **内凹 / 外凸判定**：
   - 计算交线处两曲面法向量 `n₁, n₂`
   - 检查局部邻域点云重心相对于二面角平分面的偏移
   - 材料在钝角侧 → **外凸焊缝（角焊）**；在锐角侧 → **内凹焊缝（坡口）**

---

## 5. 支持的曲面基元

| 曲面基元 | 当前状态 | 拟合策略 | 工业场景 |
|---------|---------|---------|---------|
| **圆柱面（完整）** | ✅ 已实现 | RLTS/WRLTS 2D圆拟合 + 轴线投影 | 直管、立柱 |
| **圆柱面（1/2, 1/4）** | 🔄 待完善 | 增加圆弧角检查 + 圆心约束优化 | 遮挡管段 |
| **椭圆柱面** | 🔄 待扩展 | 代数椭圆拟合（3自由度） | 椭圆管、异形挤压型材 |
| **圆台面（锥面）** | 🔄 待扩展 | 半径-高度线性回归 / 广义圆柱坐标 | 锥形过渡段、变径管 |
| **球面 / 球冠** | 🔄 待扩展 | 3D 代数球面拟合（线性化求解） | 封头、球罐 |
| **平面** | 🔄 待扩展 | RANSAC 平面拟合 | 法兰、底板 |

> **扩展原则**：所有基元共享同一套「鲁棒采样 → 代数拟合 → 加权精修 → 内点验证」框架，仅需替换具体拟合核函数。

---

## 6. Roadmap / 后续改进计划

### Phase 1: 核心验证（当前 → 近期）

- [ ] 部分圆柱面（1/2、1/4）鲁棒性测试与数据集构建
- [ ] 伪圆柱拒绝机制：内点比例 + 残差分布 + 轴向连续性联合判定
- [ ] 完整圆柱与平面的相交求交线（焊缝提取基础）
- [ ] 递归分割 + 欧拉分割框架代码实现

### Phase 2: 基元扩展

- [ ] **圆台识别**：沿轴线切片半径回归，检测锥度变化
- [ ] **椭圆柱扩展**：圆拟合后约束松弛为椭圆，长/短半轴差异判定
- [ ] **球面扩展**：3D 代数拟合，与圆柱残差分布的各向同性特征区分
- [ ] **平面基元**：RANSAC 平面作为递归终止后的默认候选

### Phase 3: 焊缝语义提取

- [ ] 交线解析解精确提取（圆柱-圆柱、圆柱-平面、圆台-圆柱）
- [ ] **内凹 / 外凸自动分类**：基于局部邻域重心偏移与二面角分析
- [ ] 焊缝几何参数输出：焊脚尺寸、坡口角度、根部间隙

### Phase 4: 工程化与数据集

- [ ] 参数化 CAD 模型生成（OpenCASCADE / CadQuery）→ 点云采样 → 数据集归档
- [ ] 多噪声等级测试（0mm / 1mm / 5mm 高斯噪声）
- [ ] 现场激光扫描数据接入（无 CAD 模型场景）
- [ ] 与神经网络方法（如 Stanford 的连续曲面识别网络）的对比实验

---

## 7. 专题博客计划

将本项目涉及的关键算法逐一拆解，形成「工业点云几何解析」专题系列：

1. **《从 RANSAC 到 RLTS：鲁棒圆拟合的统计学原理》**

   - 最小二乘圆的缺陷、LTS 的 breakdown point、迭代精修策略

2. **《DetMCD + Robust PCA：如何让点云轴线估计不受野值影响》**

   - 最小协方差行列式、C-step 迭代、特征值间距与几何形态判据

3. **《圆柱面的代数拟合：2D 圆如何决定 3D 管段参数》**

   - 投影矩阵构建、圆心反投影、长度与中心修正公式推导

4. **《从点云到焊缝：工业管节点焊缝提取完整 Pipeline》**

   - 递归分割、欧拉连通域、交线数值求解、内凹/外凸判定

5. **《统一几何基元框架：圆柱、圆台、椭圆柱、球面的同构扩展》**

   - 各类曲面的代数表示、拟合核函数替换策略、模型选择（AIC/BIC）

6. **《无 CAD 模型的工业检测：激光扫描 + 纯几何识别实战》**

   - 现场数据预处理、算法参数调优、与深度学习方法的互补性分析

---

## 8. 项目文件结构

```ini
.
├── include/
│   ├── cylinder_fitter.h          # 圆柱拟合核心类
│   ├── circle_fitter.h            # 2D 圆拟合（Hyper/Pratt/Taubin）
│   ├── robust_pca.h               # DetMCD + Robust PCA
│   └── point_cloud_segmentation.h # 分割、聚类、内点提取
├── src/
│   ├── cylinder_fitter.cpp        # RLTS / WRLTS 实现、参数整合
│   ├── circle_fitter.cpp          # 代数圆拟合与残差计算
│   ├── robust_pca.cpp             # 鲁棒统计估计
│   ├── point_cloud_segmentation.cpp # 欧氏聚类、递归分割、文件 IO
│   └── main.cpp                   # 命令行入口、结果保存、Mesh 生成
├── data/                          # 测试点云（.pcd / .ply）
├── docs/
│   └── images/                    # README 配图
├── README.md                      # 本文件
└── CMakeLists.txt
```

---

## 9. 关键算法参数说明

| 参数 | 符号 | 推荐值 | 物理意义 |
|------|------|--------|---------|
| 内点残差阈值 | `m_inlier_threshold` | 0.05 m | 点到圆柱面距离容差 |
| RLTS 采样子集 | `h0` | 3 | 最小采样数（3点定圆） |
| 外点比例假设 | `outlier_ratio` | 0.5 | 假设最多 50% 野值 |
| 置信概率 | `probability` | 0.99 | RANSAC 式迭代终止概率 |
| 欧氏聚类容差 | `cluster_tolerance` | 0.2 m | 欧拉分割连通阈值 |
| 最小聚类点数 | `min_cluster_size` | 20 | 过滤碎片噪声 |

---

## 10. 引用与致谢

- **RLTS / WRLTS 圆拟合**：基于 Chernov 代数圆拟合与 Rousseeuw LTS 估计框架
- **DetMCD**：Hubert & Debruyne, *Minimum covariance determinant*, 2010
- **PCL**：Point Cloud Library (https://pointclouds.org/)
- **Eigen**：高性能 C++ 线性代数库 (https://eigen.tuxfamily.org/)

---

## 11. 联系方式 / 贡献

欢迎提交 Issue 与 PR！

- 如果你有**现场工业扫描数据**愿意共享测试，请联系
- 如果你实现了**圆台 / 椭圆 / 球面扩展**，欢迎提交 PR 合并到 `feature/primitives` 分支

> **声明**：本项目为学术研究用途，核心算法不依赖预训练模型，可完全离线运行，适用于工厂现场无网络环境下的几何检测任务。

---

## 12. 参考文献与核心论文

本项目是对以下论文的 C++ 工程复现与扩展：

> **Nurunnabi, A., Sadahiro, Y., Lindenbergh, R., & Belton, D. (2019).**  
> *Robust cylinder fitting in laser scanning point cloud data.*  
> **Measurement, 138, 632–651.**  
> https://doi.org/10.1016/j.measurement.2019.01.095

### 论文核心贡献

该论文提出了两种鲁棒圆柱拟合算法 **RLTS**（Repeated Least Trimmed Squares）与 **WRLTS**（Weighted RLTS），主要特点包括：

| 特性 | 说明 |
|------|------|
| **鲁棒 PCA** | 采用 DetMCD（Deterministic Minimum Covariance Determinant）替代经典 PCA，抵抗野值对轴线方向估计的污染 |
| **鲁棒圆拟合** | 将 3D 点云投影到横截面后，使用 RLTS / WRLTS 进行抗野值圆拟合，支持部分圆弧数据 |
| **高崩溃点** | 可处理高达 **25% 聚集型野值** 和 **70% 分散型野值** |
| **姿态无关** | 不依赖特定圆柱朝向，支持任意空间姿态的完整 / 部分圆柱 |
| **变密度适应** | 针对激光扫描中点密度随距离和入射角衰减的问题，采用轴线投影极值修正中心估计 |

### 本项目的复现与扩展

本项目在论文算法基础上进行了以下工程化改进与功能扩展：

1. **C++ 工程实现**：将论文中的 MATLAB 算法移植为基于 PCL + Eigen3 的 C++ 工程代码
2. **部分圆柱支持**：增加了短粗管（圆盘状）与局部遮挡圆柱的轴线方向自动判据
3. **递归分割框架**：从单圆柱拟合扩展到多基元场景的自动分割与识别
4. **焊缝语义提取**：在基元识别基础上，增加了交线计算与内凹/外凸焊缝分类的接口设计
5. **基元扩展路线**：设计了向椭圆柱、圆台、球面等曲面扩展的统一代数拟合框架

### 其他相关文献

- **Hubert, M., Rousseeuw, P. J., & Branden, K. V. (2005).** ROBPCA: a new approach to robust principal component analysis. *Technometrics, 47*(1), 64–79.
- **Rousseeuw, P. J., & van Driessen, K. (1999).** A fast algorithm for the minimum covariance determinant estimator. *Technometrics, 41*(3), 212–223.
- **Chernov, N., & Lesort, C. (2005).** Least squares fitting of circles. *Journal of Mathematical Imaging and Vision, 23*(3), 239–251.
- **Pratt, V. (1987).** Direct least-squares fitting of algebraic surfaces. *ACM SIGGRAPH Computer Graphics, 21*(4), 145–152.

---

*本项目为学术研究用途，核心算法实现遵循原论文的统计原理，并在工程层面进行了面向工业检测场景的扩展与优化。编辑仓促，如有疏漏请联系指正。*

*Last Updated: 2026-05-19*
