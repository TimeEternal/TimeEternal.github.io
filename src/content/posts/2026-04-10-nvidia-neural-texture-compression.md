---
title: "NVIDIA Neural Texture Compression (NTC)：纹理压缩的原理与取舍"
published: 2026-04-10
description: "比较 NVIDIA NTC 的加载时、采样时和按反馈解压，说明包体、显存与 GPU 耗时该如何一起测量。"
image: "/images/covers/2026-04-10-nvidia-neural-texture-compression.webp"
tags: ["NVIDIA", "GPU", "纹理压缩", "AI", "游戏技术"]
category: 技术分享
draft: false
---

> **摘要**：NTC 把一组材质纹理编码成潜在特征和小型神经网络。加载时转成 BCn 可以减少包体和传输量，但常驻显存仍按 BCn 计算；渲染时直接从 NTC 采样则能压低纹理显存，代价是增加着色器计算。该选哪种，要先看项目卡在 I/O、显存还是 GPU 帧时间。

## 核心亮点

- **联合压缩**：把反照率、法线、粗糙度等材质纹理分量一起编码，利用它们共享的边缘和细节。
- **按需重建**：编码时训练并保存小型网络，解码读取对应纹素的潜在特征并执行推理。结果由已编码数据决定，是有损重建，不会自由生成纹理细节。
- **质量随素材变化**：[NVIDIA 的 SIGGRAPH 研究示例](https://research.nvidia.com/labs/rtr/neural_texture_compression/)展示了特定材质在内存更少的情况下每轴提高 4 倍分辨率（纹素数 16 倍）。这是样例结果，不是每套材质或整款游戏的承诺。

## 技术原理

```text
原始材质纹理 → 离线编码 → [潜在特征 + 小型网络权重] → GPU 解码 → 纹素
```

常见 PBR 材质可以用 3 个分量存反照率，2 个存法线 XY，再分别为粗糙度、金属度和环境光遮蔽各留 1 个分量。SDK 支持在一套纹理中联合处理最多 16 个分量。比特率可通过潜在特征的尺寸和精度调节；选档时要看最终着色效果，不能只看整组纹理的 PSNR。

### 解压缩模式

| 模式 | 在哪解码 | 主要取舍 |
|------|----------|----------|
| Inference on Load | 加载时解码并转码为 BCn | 缩小包体和传输量，保留常规 BCn 采样，需测转码时间和峰值显存 |
| Inference on Sample | 渲染时在着色器里按需重建纹素 | 降低纹理常驻显存，增加采样计算，需测热点材质的 GPU 耗时 |
| Inference on Feedback | 根据采样反馈解码用到的纹理块，存入稀疏 BCn 纹理 | 只保留所需块，多了一套反馈与缓存，需要验证平台支持和镜头切换表现 |

## 性能对比

下表按 [RTXNTC SDK 的 2K × 2K 材质组算例](https://github.com/NVIDIA-RTX/RTXNTC)换算为每纹素位数，不计 mip 链、转码临时分配或引擎其他资源。三个 BCn 纹理分别承载反照率、法线，以及打包后的粗糙度、金属度和环境光遮蔽。

| 压缩方式 | 磁盘及传输 | 常驻显存 |
|----------|------------|----------|
| 原始数据 | 64 bit/纹素 | 64 bit/纹素 |
| BCn | 24 bit/纹素 | 24 bit/纹素 |
| NTC：加载时转成 BCn | 约 5 bit/纹素 | 24 bit/纹素 |
| NTC：采样时解码 | 约 5 bit/纹素 | 约 5 bit/纹素 |

采样时模式在这个算例中可减少约八成**该材质组**的常驻纹理占用；总显存、加载速度与帧率仍需在项目里分别测量。

## 硬件支持

SDK 提供 Vulkan 和 Direct3D 12 路径。协作向量（Cooperative Vector）能加速小型网络推理，也有 DP4a 或整数运算的回退路径。支持推理不代表在目标硬件上值得开启，特别是高覆盖率材质的采样成本。当前 SDK 将 Direct3D 12 的 LinAlg 加速列为预览测试功能，不能按可发货功能规划。驱动、Shader Model、功能和示例的限制请随 SDK 版本核对 [官方系统要求](https://github.com/NVIDIA-RTX/RTXNTC#system-requirements)。

## 开发资源

[RTXNTC SDK](https://github.com/NVIDIA-RTX/RTXNTC) 提供核心库、命令行压缩工具、查看器和渲染示例。适合先选一组代表性材质走通测试，而不是直接替换整套纹理管线。

1. **先做 BCn 基线**：保留相同分辨率、mip、材质设置、相机和光照。记录包体、首次加载耗时、峰值和常驻显存、GPU 帧时间。
2. **对照两种解码路径**：包体或 I/O 是瓶颈时先试加载时转码；常驻显存不足且 GPU 尚有余量时再试采样时解码。
3. **看最终画面**：重点对照法线和粗糙度在侧光、近景、远处 mip、运动中的误差，再确认最低目标硬件可接受。

## 总结

NTC 把一部分纹理存储成本换成了解码计算。最实用的判断依据是同一场景里节省了多少常驻显存、增加了多少 GPU 时间，以及画质是否符合目标。

**参考资料**：
- [NVIDIA Research：Random-Access Neural Compression of Material Textures](https://research.nvidia.com/labs/rtr/neural_texture_compression/)
- [NVIDIA RTXNTC SDK](https://github.com/NVIDIA-RTX/RTXNTC)
