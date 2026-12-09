---
title: 深入理解 BatchRendererGroup：从渲染批处理的前世今生说起
published: 2026-03-13
description: "从早期的 Draw Call 优化到 BatchRendererGroup，比较 GPU Instancing、SRP Batcher 与 BRG 的分工，附实例颜色验证和性能选型建议。"
image: ""
tags: ["Unity", "图形渲染", "GPU优化", "BatchRendererGroup", "SRP", "DOTS", "性能优化"]
category: 图形编程
draft: false
---

地图上放着六块路标，各有一种颜色，共用一个四边形网格、一张图集和一个不透明材质。摄像机第一次看见 0、2、5 号，镜头往右移后只看见 2、4 号。六块路标都没动，图集也没变。

如果你来写渲染代码，第二帧要再传一次六份矩阵吗？那张图集也要再传一次吗？为什么明明什么都没改，CPU 却还要做事？先把已有的绘制方案拆开看，再沿着这两帧走一遍。本文采用 **Unity 2022.3 LTS 的 BatchRendererGroup（BRG）接口**；下面所有数字都是这个六实例算例的推导。

## 一、批处理省下了哪些工作？

<span id="先分清三笔开销"></span>

### 1.1 先分清三笔开销

一次绘制需要告诉图形系统画哪个网格、用哪个着色器和材质、画多少份。CPU 会准备命令和资源绑定，GPU 随后执行顶点与像素工作。命令引用一个已经加载的网格或纹理时，顶点和纹理像素都可以继续留在原来的图形资源里。把一个绘制调用理解成“重新把整套素材传一遍”，很容易优化错地方。

假设六个物体原本分别提交，先只考虑一个材质的单个 pass。几种常见方案花力气解决的问题不同。

| 做法 | 用六块路标来理解 | 仍要付出的成本 |
| --- | --- | --- |
| 静态批处理 | 预先把静态几何变换到公共空间并放进共享缓冲，方便连续绘制 | 重复使用同一网格时可能产生重复顶点。可见子集、材质和 pass 会影响实际绘制数 |
| 动态批处理 | 对满足条件的小网格，CPU 可以在运行时转换、组合顶点 | 顶点属性、网格规模和渲染管线影响可用性。CPU 做这份活也需要时间 |
| GPU Instancing | 四边形只准备一份。一次实例化绘制可指定“用这份网格画三个实例”，并给各实例不同的位置和颜色 | 每个可见实例仍会运行顶点着色器，覆盖到的像素仍要着色 |
| SRP Batcher | 多个绘制使用同一着色器变体时，复用材质常量等准备工作，降低逐次提交的 CPU 成本 | 多块路标依然可以对应多条绘制。应同时看 CPU 时间和绘制数 |
| BRG | 你保管实例属性，按视图给 Unity 一份可见名单及绘制命令；Unity 通过 SRP 和 DOTS Instancing 着色器完成绘制 | 要自行安排属性更新、可见性、LOD、命令分组和资源生命周期 |

这些做法解决的开销可以同时存在。例如 BRG 用到了实例化，Unity 2022.3 的这条路径也依赖 SRP Batcher。固定镜头、材质、分辨率和阴影设置，分开看主线程、渲染线程和 GPU 时间，才知道值得改哪一层。[Unity 2022.3 的 SRP Batcher 工作方式](https://docs.unity3d.com/2022.3/Documentation/Manual/SRPBatcher.html)

<span id="instancing-从哪里拿到每份不同的数据"></span>

### 1.2 Instancing 从哪里拿到“每份不同”的数据？

先想象只画红、蓝两块路标。一个四边形的四个角都要读自己的顶点位置和 UV；红色路标的四个角还要共用第一份变换和颜色，蓝色路标的四个角共用第二份。**顶点编号回答“这是网格的哪个角”，实例编号回答“这次画的是哪一份”。** 两种数据按不同的速度向前走。

在 LearnOpenGL 的例子里，顶点数据来自网格缓冲，每实例偏移来自另一个缓冲。`glVertexAttribDivisor(location, 1)` 让这个属性每画一个实例才向前取一个值。随后调用实例化绘制，GPU 就能用同一份网格在不同位置画多份。换到传统 Unity 显式实例化接口，同样要让 CPU 提供的矩阵、颜色数组与 shader 声明的实例属性一一对应；给某个场景 Renderer 单独设置属性，影响的是那个 Renderer 自己的绘制。[LearnOpenGL 的实例化示例](https://learnopengl.com/Advanced-OpenGL/Instancing) · [Unity 2022.3 的实例化着色器](https://docs.unity3d.com/2022.3/Documentation/Manual/gpu-instancing-shader.html)

BRG 在本例中多了一层映射。可见实例有时是 0、2、5，数量虽是三，数据却散布在六个固定位置。于是我们让这次绘制的第 0、1、2 份先查名单，分别去读第 0、2、5 号槽位。**镜头移动时改名单，就可以继续沿用原来的属性地址。**

![六个实例槽位保持不变；两个视图结果分别引用 0、2、5 和 2、4，只有可见名单随之改变](/images/brg-guide/instance-visibility.svg)

## 二、六块路标怎样通过 BRG 画出来？

<span id="先在-unity-里跑通最小例子"></span>

### 2.1 先在 Unity 里跑通最小例子

1. 选 Unity 2022.3 支持的图形 API，以及 URP、HDRP 或兼容的自定义 SRP。启用 SRP Batcher。Built-in Render Pipeline 不支持这里的 BRG 路径。
2. 按官方示例启用 **Allow ‘unsafe’ Code**，在 Graphics 设置把 **BatchRendererGroup variants** 设为 **Keep all**。还要确保目标 Player 构建保留用到的 DOTS Instancing 着色器变体。使用 BRG 本身不要求安装 ECS。
3. 先照官方 *Creating draw commands* 页面使用它给出的完整脚本及相同的网格、材质配置。示例初始放置三份实例，写入红、绿、蓝三种颜色，且把三份都列为可见。先在画面确认三种颜色，再用 Frame Debugger 核对相应 pass 的网格和材质。这一步通过后，再把可见名单改为仅 `[0, 2]`，同步改 `visibleCount` 与 `visibleInstanceCount` 为 2；只应看见红、蓝两份。随后只改 2 号的颜色，确认只有它变化。

下文用六块路标解释部分更新和裁剪。代码框均是围绕一项机制的**示意片段**，可运行脚本、回调完整签名、分配和初始化细节见相同版本官方例子。[项目与平台要求](https://docs.unity3d.com/2022.3/Documentation/Manual/batch-renderer-group-getting-started.html) · [完整三实例绘制示例](https://docs.unity3d.com/2022.3/Documentation/Manual/batch-renderer-group-creating-draw-commands.html)

<span id="初始化一次把实例属性放到哪里"></span>

### 2.2 初始化一次：把实例属性放到哪里？

先创建 BRG 并注册网格、材质，得到 `meshID` 和 `materialID`。接着创建 `GraphicsBuffer`，把六块路标的变换与颜色写进去。`AddBatch` 把一组属性元数据与缓冲关联，返回 `batchID`。这个 ID 告诉后面的绘制去哪里解释实例属性。**建好一个 batch 还没有指定本次摄像机该画谁。**

沿用官方示例的属性布局，在本例中给六个槽位各留两份 48 字节的打包仿射矩阵，以及一个 16 字节的颜色。每个数组单独连续存放。矩阵按四列分别取前三个分量，最后一列保存平移分量；这里要把 CPU 端写出的 12 个浮点数顺序与 shader 约定对上。

| 字节范围（含首尾） | 内容 | 算法 |
| --- | --- | --- |
| 0–63 | 预留的零值区 | 官方示例把开头的 64 字节清零 |
| 64–95 | 填充 | 把下一段起点放在 48 的整数倍上，便于用官方示例的矩阵数组做 SetData |
| 96–383 | 六个 ObjectToWorld | 96 + 6 × 48 = 384 |
| 384–671 | 六个 WorldToObject | 384 + 6 × 48 = 672 |
| 672–767 | 六个 BaseColor | 672 + 6 × 16 = 768 |

取一次具体值。2 号路标的颜色从 **672 + 2 × 16 = 704** 字节开始。要把它从青色改为白色，只须改颜色区这一项。按示例的 Raw 缓冲布局，调用 `SetData` 时目标起点按传入元素类型换算。例如传一个 `Vector4[]`，这里的目标索引就是 704 ÷ 16 = 44；传打包矩阵数组则按每项 48 字节换算。把字节地址 704 直接填到元素索引的位置，会写错地方。

```csharp
// 示意：沿用上表，colors 是六个 Vector4，buffer 仍是初始化时的缓冲。
colors[2] = Vector4.one;
int firstColorElement = 672 / 16;
buffer.SetData(colors, 2, firstColorElement + 2, 1);
```

元数据把这个布局告诉 shader。按 Unity 默认 DOTS Instancing 访问宏的约定，每个属性有一个 32 位值；最高位设 1 表示按实例索引取数组元素，其余位给出该属性数组的起始字节地址。本例 `_BaseColor` 的元数据就是 `0x80000000u | 672u`。shader 已经有正确的实例索引后，读取颜色的过程可写成下面这样。

```hlsl
// HLSL 示意，仅展示在合适的 DOTS Instancing 变体中读取属性这一步。
// 假设 _BaseColor 已按材质及 DOTS 实例属性声明，且当前阶段已设置实例 ID。
float4 tint = UNITY_ACCESS_DOTS_INSTANCED_PROP_WITH_DEFAULT(float4, _BaseColor);
```

这个宏在最高位为 0 时可以退回材质默认值。其他访问宏可以采用不同的回退约定，写 shader 时应查自己实际用的那个。64 字节零值区、32 字节填充和上述地址来自所选示例布局；更换属性或实例容量要重算地址。部署前还应读取 `BatchRendererGroup.BufferTarget` 确认当前图形 API 接受的目标。使用常量缓冲的平台要满足该后端的窗口大小和对齐要求。[官方属性布局](https://docs.unity3d.com/2022.3/Documentation/Manual/batch-renderer-group-creating-batches.html) · [DOTS Instancing 属性与读取宏](https://docs.unity3d.com/2022.3/Documentation/Manual/dots-instancing-shaders.html) · [查询当前后端的 BufferTarget](https://docs.unity3d.com/2022.3/Documentation/ScriptReference/Rendering.BatchRendererGroup.BufferTarget.html)

<span id="每次剔除产生可见名单和绘制命令"></span>

### 2.3 每次剔除：产生可见名单和绘制命令

Unity 调用 `OnPerformCulling` 时会给出一次剔除所需的视图数据。比如检查路标的世界空间包围盒是否完全落在视锥外，就能过滤掉这次看不见的路标。路标网格很大时，只测试中心点会让边缘过早消失。若另外设置了 BRG 的全局包围盒，也要能覆盖路标的活动范围，避免整组提前被剔除。

回调要同时回答 **哪几个槽位可见** 和 **用什么画**。第一帧的输出可以这样表达。

```text
visibleInstances = [0, 2, 5]            // 名单中的值是实例槽位
command[0] = {
    batchID = signs, meshID = quad, materialID = signMaterial,
    submeshIndex = 0, visibleOffset = 0, visibleCount = 3
}
range[0] = { drawCommandsBegin = 0, drawCommandsCount = 1, filterSettings = … }
```

`visibleOffset` 从**名单**的哪个位置开始数，`visibleCount` 说取多少项。假如 5 号必须换另一个材质，可以让第一条命令取 `offset=0, count=2`，得到 0、2；第二条换材质，取 `offset=2, count=1`，得到 5。这个 2 表示名单下标，名单里写着的 5 才是要去缓冲里查的槽位。若两条命令的过滤设置相同，一个 range 可以覆盖它们两条。Unity 再根据 pass、平台限制等组织实际绘制，因此应在目标 pass 里观察真实命令数。

第二帧镜头右移，设可见结果为 `[2, 4]`，一个材质的命令将 `visibleCount` 改为 2。因为实例都没动，六份变换和颜色可继续使用；光源阴影视图或另一台相机可能需要不同名单。裁剪工作量要按实际回调及视图计算。透明标牌另有混合顺序需求，本例选不透明材质，就是为了让前后顺序不影响颜色验证。

数量上来后，可以让 Job 分块测试包围盒并写出可见索引。若异步生成输出，回调应返回代表**全部输出均已写完**的 JobHandle，让渲染端能正确等待。官方示例用 `Allocator.TempJob` 分配交给 Unity 的命令、范围和索引数组；这些回调输出由 Unity 消费后释放。自己长期持有的 GPU 实例缓冲则归自己的渲染器管理，销毁渲染器或换缓冲时要处理仍在使用它的工作并释放对应资源。[绘制命令、范围及输出内存的示例](https://docs.unity3d.com/2022.3/Documentation/Manual/batch-renderer-group-creating-draw-commands.html)

<span id="相机动路标动图集变分别更新什么"></span>

### 2.4 相机动、路标动、图集变，分别更新什么？

| 本帧发生的变化 | 实例属性 | 名单与命令 | 纹理 |
| --- | --- | --- | --- |
| 相机右移，六块路标都静止 | 原六个槽位继续使用 | 产生本视图的可见结果，例如 2、4 | 继续采样原图集 |
| 只移动 2 号 | 更新 2 号的相应正逆变换，同时更新 CPU 端用于裁剪的包围盒 | 根据新边界判断是否仍可见 | 图像像素没有变化 |
| 只把 2 号改成白色 | 改颜色区 704 字节起的一个 Vector4 | 若可见性和材质一致，命令分组可保持 | 可继续用同一张图集 |
| 同一张图集换到另一块图标 | 若 shader 自定义了每实例 UV 矩形，改该实例的 UV 属性；这需扩充前面的示例布局 | 使用相同材质的实例仍可分为一组 | 像素已经在图集中，可直接采样另一块 |
| 程序在 CPU 上重画了图集像素 | 单纯改颜色或 UV 都无法代替像素更新 | 采样的材质可以不变 | 按纹理 API 的流程上传修改后的像素，例如写完 Texture2D 后调用 Apply |

因此“持久化”有一个很具体的意思：**在持有这块 GraphicsBuffer 的这些帧中，程序只更新发生变化的实例属性，未变的数据仍可从这个图形资源读取。** 资源实际位于独立显存还是共享内存受硬件及驱动管理。一次绘制仍需使正确的纹理对 shader 可见（绑定或复用已有绑定）；绑定已有纹理、从纹理采样、把 CPU 修改后的像素上传，是三种不同的操作。常规 Instancing 路径同样可以反复引用一张已经加载的纹理。[Unity 2022.3 的 Texture2D.Apply](https://docs.unity3d.com/2022.3/Documentation/ScriptReference/Texture2D.Apply.html)

<span id="怎样判断值得换成-brg"></span>

## 三、怎样判断值得换成 BRG？

用同一场景录三段操作。第一段只移动镜头，所有实例属性保持静止；第二段让少量路标移动或变色；第三段让全部实例移动。用相同设备、图形 API、分辨率、可见数量和 pass 配置对比已有路径与 BRG，并且让旧路径也有相同的裁剪条件。先确认输出画面相同，再比较成本。

| 你想知道什么 | 记录什么 | 可以怎么解释 |
| --- | --- | --- |
| 持久化是否减少了重复更新 | 在自己的上传处统计调用次数及请求写入的逻辑字节数 | 本例六份完整属性为 6 × (48 + 48 + 16) = 672 字节；只改一个颜色时，代码请求写 16 字节。该差值不等同于总线实际传输量 |
| 可见性计算值不值 | 在 CPU Timeline 记录剔除回调、Job 运行及等待，按视图记录候选数和可见数 | 多个视图可能重复付出剔除成本；可见数下降也可能减少 GPU 工作 |
| 慢在提交还是着色 | 比较主线程、渲染线程、GPU 帧时间，并在 Frame Debugger 对照各 pass 的绘制 | 若瓶颈在透明覆盖或材质 shader，减少实例重传后仍可能看不到 GPU 帧时间下降 |

如果现有显式实例化已经很便宜，而主要开销是像素填充，应先处理覆盖面积和材质。反过来，大量静止实例只有少量属性变化，却每帧重新组装、提交整批数据，正适合用上面的对照实验验证 BRG。决定是否迁移的依据，是哪笔开销在你的目标设备上真的降下来了。

