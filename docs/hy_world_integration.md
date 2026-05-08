# HY-World-2.0 与 Drive-JEPA 融合方案说明

## 1. 结论先说

在当前 Drive-JEPA 代码结构下，如果你的原则是：

- 冻结 Drive-JEPA encoder
- 冻结 HY encoder
- 主要只训练 adapter

那么最推荐的方案不是 token 对齐，而是：

**在 perception-based 分支中，把 HY-World-2.0 产出的几何结果变成 ego-BEV 几何先验，然后通过一个小 adapter 注入到 Drive-JEPA 的 trajectory BEV query 中。**

这是当前最稳、最符合现有代码结构、也是工程代价最低的融合方式。

---

## 2. 先解释几个概念

### 2.1 什么是 token

在 Transformer 体系里，token 可以理解成一个固定长度的向量，用来表示某个局部信息块。

常见例子：

- 一张图像切成很多 patch，每个 patch 编成一个向量，这个向量就是 image token。
- 一张 BEV 特征图里的一个网格，或者一个轨迹点位，也可以编码成一个向量，这也是 token。
- 一个状态量，比如速度、方向盘、姿态，也可以编码成一个 token。

所以 token 本质上不是文字，而是一个语义压缩后的向量表示。

### 2.2 Drive-JEPA 里的 token 是什么

Drive-JEPA 里有两条路线，它们用的 token 不一样。

#### perception-free

perception-free 在 `navsim_v1` 里，核心逻辑是：

- 图像 encoder 把图像变成 image tokens
- ego 状态变成一个 status token
- 然后把它们拼起来送进 Transformer

也就是说，这条线里的 token 更接近“图像 patch token + 状态 token”。

#### perception-based

perception-based 在 `navsim_v2` 里。它虽然也从图像开始，但核心不是直接拿 patch token 做规划，而是构建一组 **trajectory / BEV query tokens**。

更准确地说，这里的 `bev_feature` 不是传统意义上一整张 dense BEV feature map，而是：

- `proposal_num x num_poses`
- 每个 proposal 的每个轨迹点对应一个 query token

这些 token 经过 BEVFormer 风格的 refiner，与图像特征交互，最后用于：

- proposal refinement
- score prediction
- 可选的 map / agent 辅助头

因此，perception-based 的核心 token 其实更像：

**“顶视角下、与轨迹 proposal 对齐的 query token”**

而不是普通图像 patch token。

### 2.3 HY-World-2.0 里的 token 是什么

HY-World-2.0 内部也有 token。

它的 WorldMirror 模型里有：

- patch tokens
- camera tokens
- reg tokens
- 更高层的 `token_list`

这些 token 是 HY 内部的视觉几何表征，服务于它自己的任务：

- depth
- normal
- camera
- point cloud
- 3DGS

也就是说，HY 的 token 是“为了 3D 几何重建训练出来的隐空间向量”。

---

## 3. 什么叫 token 对齐

### 3.1 直观解释

token 对齐，指的是：

**想办法让 HY 的隐空间 token 和 Drive-JEPA 的隐空间 token 变得可比较、可拼接、可互相注意。**

常见做法包括：

- 用一个 projector / adapter 把 HY token 投影到 Drive-JEPA 的维度
- 直接把 HY token 追加到 Drive-JEPA 的 token 序列后面
- 让 Drive-JEPA token 对 HY token 做 cross-attention
- 加一个对齐损失，比如 MSE / cosine / contrastive loss，让两个模型的 token 在语义上更接近

### 3.2 一个简单例子

假设：

- Drive-JEPA 的 token 维度是 256
- HY 的 token 维度是 1024

那 token 对齐通常会做：

1. 用一个线性层把 HY 的 1024 维压到 256 维。
2. 把压完的 HY token 加到 Drive-JEPA token 序列里。
3. 让 Drive-JEPA 的 Transformer 在这些 token 上继续做 attention。

### 3.3 为什么我不推荐你先做 token 对齐

因为在“两个 encoder 都冻结，只训练 adapter”的条件下，token 对齐通常不稳定，原因有三个。

#### 原因 1：两边 token 的语义不一样

HY token 是为几何重建学的。

Drive-JEPA token 是为驾驶规划、proposal 打分、轨迹 refinement 学的。

它们虽然都是 token，但不在同一个任务空间里。

#### 原因 2：两边 token 的位置定义不一样

HY token 大多还是图像或多视角上下文里的 token。

Drive-JEPA perception-based 里的 token 已经是 proposal / trajectory 对齐的顶视角 query token。

这两者天然不共形。

#### 原因 3：只训练 adapter 时，可学习自由度太小

如果两个 encoder 都冻结，那么 adapter 只能在两个已经固定的隐空间之间“硬凑对齐”。

这在实验上往往会出现：

- 很难收敛
- 收敛了也不稳定
- 对 batch、lr、初始化比较敏感
- 需要更大的数据量才容易学出收益

所以 token 对齐不是不能做，而是更适合作为第二阶段增强方案，而不是第一阶段主方案。

---

## 4. 什么是 BEV 先验

### 4.1 直观解释

BEV 是 Bird's-Eye View，也就是自车坐标系下的俯视表示。

所谓 HY 几何 BEV 先验，指的是：

**先用 HY 从多视角图像恢复几何信息，再把这些几何信息投到 ego-centric top-down 网格里，形成一张带几何语义的 BEV 图，再把它作为 Drive-JEPA 的额外输入。**

### 4.2 它不是“把 HY 的图像特征硬拼进去”

这里的重点是“显式几何”。

你不是直接拿 HY 的 latent token 去拼，而是先把 HY 的输出转成规划真正需要的信息，比如：

- free space
- occupancy
- obstacle height
- ground height
- vertical structure
- normal z
- confidence / visibility

这些量放到 ego-BEV 网格上之后，含义就很清楚：

- 哪里是可通行区域
- 哪里是静态障碍
- 哪里几何结构陡变
- 哪里深度估计不可靠

这类先验对 planner 非常友好。

### 4.3 为什么它比 token 对齐更适合你当前设置

因为它绕开了“隐空间对齐”这个难题，直接对齐到一个更稳定的中间空间：

**几何空间 / 自车坐标系空间**

也就是说：

- HY 负责把图像解释成几何
- Drive-JEPA 负责用几何先验辅助轨迹选择

两者不需要在 latent token 语义上硬对齐。

---

## 5. perception-based 和 perception-free 的区别

### 5.1 perception-free

perception-free 更像：

- 图像 token
- 状态 token
- Transformer 解码轨迹

这条路线没有显式的 BEVFormer refiner。

如果要和 HY 融合，最自然的方式就是：

- 取 HY token
- 压到同维度
- 拼到 key/value token 序列里

这正是 token 对齐路线。

问题是，这条线最依赖隐空间兼容性，所以在冻结 encoder 的前提下，我不建议你把它作为第一版。

### 5.2 perception-based

perception-based 更像：

- 图像特征作为视觉上下文
- proposal / trajectory query 作为 BEV token
- 通过 refiner 做交互
- 最后做 proposal scoring 和轨迹选择

这条线最大的优点是：

**它已经存在“顶视角规划 token”这个中间接口。**

因此 HY 输出只要先变成 BEV 几何先验，再通过 adapter 注入这些 BEV query 即可。

这和当前结构天然兼容。

---

## 6. 推荐方案的具体形式

### 6.1 总体思路

推荐你做下面这条线：

1. 用 HY-World-2.0 的 WorldMirror 从当前多视角图像中恢复：
   - depth
   - normal
   - camera
   - point cloud
2. 将这些结果转换到 ego 坐标系。
3. 栅格化成一张或多张 BEV 几何图。
4. 沿着每条 proposal 的轨迹点在这张 BEV 几何图上采样。
5. 用一个小 adapter 把采样得到的几何向量转成 Drive-JEPA 的 `tf_d_model` 维度。
6. 以 residual 或 gated residual 的方式注入 `bev_feature`。
7. 只训练这个 adapter，以及你愿意开放训练的小头。

### 6.2 一个推荐的张量设计

假设你先生成一个几何先验图：

- `hy_geom_bev: [B, Cg, Hb, Wb]`

其中 `Cg` 可以先从 5 到 8 个通道开始，例如：

- occupancy
- freespace
- height
- normal_z
- vertical_edge
- confidence

然后对 proposal 轨迹点采样后得到：

- `geom_samples: [B, proposal_num, num_poses, Cg]`

接着用一个 adapter：

- `MLP(Cg -> 64 -> tf_d_model)`

得到：

- `geom_token: [B, proposal_num, num_poses, D]`

再 reshape 成和当前 `bev_feature` 相同的形状：

- `geom_token: [B, proposal_num * num_poses, D]`

最后融合：

```python
bev_feature = bev_feature + alpha * geom_token
```

或者：

```python
gate = torch.sigmoid(gate_mlp(geom_token))
bev_feature = bev_feature + gate * geom_token
```

在第一版里，我更推荐 gated residual。

### 6.3 为什么这种设计适合冻结 encoder

因为可学习部分只剩下：

- 轨迹点采样后的几何特征压缩
- 几何特征对规划 query 的调制方式

这个任务明确、简单，而且不要求 HY latent 和 Drive-JEPA latent 本身长得像。

---

## 7. 推荐的实现顺序

### 第一阶段：最小可验证版本

目标：验证 HY 静态几何是否对轨迹选择有帮助。

建议做法：

1. 只用当前时刻多视角图像，不用时序 HY。
2. 只提取显式几何结果，不取 HY token。
3. 只做 `hy_geom_bev`。
4. 只在 proposal query 上做简单 residual adapter。
5. encoder 全冻结。
6. 先不开更复杂的 cross-attention。

这一步的目标不是最强，而是判断：

**HY 的静态几何是否能给当前 planner 带来稳定增益。**

### 第二阶段：增强版

如果第一阶段有效，再考虑：

- 引入更丰富的几何通道
- 用 cross-attention 代替简单 MLP residual
- 让 HY 几何先验不仅影响 refiner，也影响 scorer
- 让 HY 提供辅助监督，比如 occupancy / traversability

### 第三阶段：再考虑 token 对齐

只有在下面两个条件都满足时，我才建议做 token 对齐：

1. 几何先验方案已经验证有效。
2. 你希望进一步挖掘 HY latent 中比显式几何更高层的信息。

---

## 8. 在当前仓库里的推荐接入点

### 8.1 最推荐的代码位置

建议把 HY 融合做在 `navsim_v2` 的 perception-based 路线里。

比较自然的接入位置是：

- 特征构建阶段：增加 HY 几何先验的构建与缓存
- `traj_refiner` 阶段：把 HY 几何先验注入 proposal-aligned BEV query

### 8.2 建议新增的模块

建议新增下面几类模块。

#### A. HY 封装模块

例如：

- `navsim_v2/navsim/agents/drive_jepa_perception_based/hy_world_wrapper.py`

作用：

- 加载 HY pipeline 或内部 model
- 输入多视角图像
- 输出 depth / normal / camera / points

#### B. HY 几何图构建模块

例如：

- `navsim_v2/navsim/agents/drive_jepa_perception_based/hy_geom_builder.py`

作用：

- 把 HY 输出统一投到 ego 坐标系
- 栅格化成 BEV 几何图

#### C. proposal 采样 adapter

例如：

- `navsim_v2/navsim/agents/drive_jepa_perception_based/hy_adapter.py`

作用：

- 根据 proposal 轨迹点从 `hy_geom_bev` 采样
- 压到 `tf_d_model`
- 融合进 `bev_feature`

### 8.3 不建议第一版怎么做

不建议第一版：

- 直接把 HY token 拼到 image token 后面
- 直接把点云原样塞给 planner
- 直接用 3DGS 参数做融合
- 一开始就把 HY 跑成时序模型并联训练

这些都太重，也太容易把问题做复杂。

---

## 9. Hugging Face 下载 HY 权重的命令

HY 官方 Python API 支持第一次运行时自动下载：

```python
from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

pipeline = WorldMirrorPipeline.from_pretrained("tencent/HY-World-2.0")
```

如果你希望提前把权重手动下载到本地，推荐使用 `huggingface_hub` 的 CLI。

### 9.1 安装 CLI

```bash
pip install -U huggingface_hub
```

### 9.2 下载整个仓库到本地目录

```bash
huggingface-cli download tencent/HY-World-2.0 \
  --repo-type model \
  --local-dir /path/to/model_cache/HY-World-2.0
```

如果你的环境里安装的是新版 CLI，也可以用：

```bash
hf download tencent/HY-World-2.0 \
  --repo-type model \
  --local-dir /path/to/model_cache/HY-World-2.0
```

### 9.3 下载后如何加载

下载完成后，可以直接用本地路径加载：

```python
from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

pipeline = WorldMirrorPipeline.from_pretrained(
    "/path/to/model_cache/HY-World-2.0"
)
```

### 9.4 更适合当前工程的一个实际例子

如果你的目录结构是：

```text
/fs/.../proj/
  Drive-JEPA/
  HY-World-2.0/
  model_cache/
```

那更推荐这样下载：

```bash
huggingface-cli download tencent/HY-World-2.0 \
  --repo-type model \
  --local-dir /fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/driving/tfx-202/users/hyc6sgh/ykl/proj/model_cache/HY-World-2.0
```

然后在 Drive-JEPA 的 HY wrapper 里加载这个本地目录。

---

## 10. HY 项目代码应该放在哪里

这个问题要拆成两个部分看：

1. **HY 的代码仓放哪里**
2. **HY 的模型权重放哪里**

这两个答案不完全一样。

### 10.1 我的推荐结论

最推荐的结构是：

- **HY 代码仓和 Drive-JEPA 平级放置**
- **HY 权重放在两个仓库之外的共享模型目录里**
- **Drive-JEPA 里只保留 adapter 和 wrapper，不要把整个 HY 仓库手工拷进来**

推荐结构：

```text
proj/
  Drive-JEPA/
  HY-World-2.0/
  model_cache/
    HY-World-2.0/
```

### 10.2 为什么不建议直接把整个 HY 项目塞进 Drive-JEPA 根目录

原因主要有五个。

#### 原因 1：依赖冲突更难管理

HY 和 Drive-JEPA 的依赖栈不完全相同。

如果你把整个 HY 仓库直接拷到 Drive-JEPA 下面，很容易出现：

- requirements 混在一起
- PyTorch / CUDA / FlashAttention 版本绑定混乱
- 后续升级某一边时牵连另一边

#### 原因 2：Git 边界会变差

如果整个 HY 仓库被手工复制到 Drive-JEPA 里：

- 后续同步 HY 官方更新会很麻烦
- 很难看清你自己改了什么，哪些是上游更新
- PR 和代码审查会变脏

#### 原因 3：你当前做的是“调用外部能力”，不是重写 HY

你的目标是：

- 用 HY 生成几何先验
- 再喂给 Drive-JEPA

这本质上是“外部模块接入”，不是“把两个项目揉成一个项目”。

所以最好保持边界清晰。

#### 原因 4：权重本来就不应该放进 Git 仓库

无论你把 HY 代码放在哪里，模型权重都不应该和代码仓混放、也不应该提交到仓库里。

#### 原因 5：后面你很可能还会替换或升级 HY

如果未来你想：

- 升级 HY 版本
- 换成 WorldMirror 的不同 checkpoint
- 比较多个 3D 重建模型

平级仓库结构会更灵活。

### 10.3 什么情况下可以把 HY 放到 Drive-JEPA 里面

如果你的目标是：

- 把整个系统封装成一个单仓库复现实验
- 希望别人只 clone 一个仓库
- 想固定某个 HY 版本，不再频繁跟官方同步

那可以考虑把 HY 作为 **git submodule** 放到：

- `Drive-JEPA/external/HY-World-2.0`

注意，是 **submodule**，不是直接手工复制。

这是“放进 Drive-JEPA 内部”的唯一比较干净的做法。

### 10.4 当前阶段我最推荐哪种摆法

对你现在这个阶段，我最推荐：

#### 方案 A：平级代码仓 + 外部权重目录

```text
proj/
  Drive-JEPA/
  HY-World-2.0/
  model_cache/
    HY-World-2.0/
```

优点：

- 最干净
- 最适合快速实验
- 最容易独立升级 HY
- 最不容易把 Drive-JEPA 仓库搞乱

缺点：

- 需要通过 `pip install -e ../HY-World-2.0` 或 `PYTHONPATH` 来接入

#### 方案 B：Drive-JEPA/external 子模块

```text
Drive-JEPA/
  external/
    HY-World-2.0/
```

优点：

- 更方便打包成单个实验仓库
- 相对路径管理更简单

缺点：

- 依赖和环境边界没有平级仓库那么清晰
- 以后升级 submodule 也需要额外维护

### 10.5 我最终的建议

**当前阶段优先选方案 A：平级放置。**

理由是你现在还在探索集成方式，结构应该尽量松耦合。

Drive-JEPA 里只保留：

- wrapper
- geometry builder
- adapter
- config

HY 代码仓保持独立，HY 权重保持独立。

等方案稳定、实验固定之后，如果你确实需要把它整理成单仓库，再把 HY 作为 submodule 放进 `Drive-JEPA/external` 里。

---

## 11. 推荐的目录布局

建议最终采用下面这种布局：

```text
proj/
  Drive-JEPA/
    docs/
    navsim_v2/
    external/                # 可选，后期稳定后再考虑
  HY-World-2.0/
  model_cache/
    HY-World-2.0/
```

再配合下面两个动作：

### 11.1 安装 HY 为可编辑包

```bash
cd /fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/driving/tfx-202/users/hyc6sgh/ykl/proj/HY-World-2.0
pip install -e .
```

### 11.2 在 Drive-JEPA 里通过本地权重目录加载

```python
pipeline = WorldMirrorPipeline.from_pretrained(
    "/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/driving/tfx-202/users/hyc6sgh/ykl/proj/model_cache/HY-World-2.0"
)
```

---

## 12. 一句话总结

如果你现在只想做一个成功概率高、适合冻结 encoder + 训练 adapter 的版本，那么应当：

**选 perception-based，使用 HY 的显式几何结果构建 ego-BEV 几何先验，沿 proposal 轨迹采样，再用小 adapter 注入 Drive-JEPA 的 BEV query。**

而 token 对齐则是后续增强方向，不应该作为第一版主方案。