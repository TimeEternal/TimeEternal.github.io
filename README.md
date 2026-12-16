# 时光静逸

> 凡心所向，素履以往；生如逆旅，一苇以航。

个人技术博客源码仓库，在线访问：[blog.timeeternal.cn](https://blog.timeeternal.cn) · [文章归档](https://blog.timeeternal.cn/archive/) · [关于](https://blog.timeeternal.cn/about/) · [RSS](https://blog.timeeternal.cn/rss.xml)

主要记录游戏开发、性能优化、图形渲染、C++ / Unity 工程实践，以及 AI Agent 与行业观察。

## 精选文章

### 游戏开发与图形性能
- [写给 C 程序员的 C++20 资源缓存入门：从 4 字节看懂所有权](https://blog.timeeternal.cn/posts/cpp20-resource-cache/)
- [SLG 大世界的单位生命周期：从 AOI 更新到短时复用](https://blog.timeeternal.cn/posts/slg-world-unit-lifecycle/)
- [大世界行军优化：从寻路算法到服务器架构的全面实践](https://blog.timeeternal.cn/posts/slg-world-march-optimization/)
- [NVIDIA Neural Texture Compression (NTC)：纹理压缩的原理与取舍](https://blog.timeeternal.cn/posts/2026-04-10-nvidia-neural-texture-compression/)
- [深入理解 BatchRendererGroup：从渲染批处理的前世今生说起](https://blog.timeeternal.cn/posts/batch-renderer-group-deep-dive/)
- [游戏开发中的状态机模式：从入门到精通的完整指南](https://blog.timeeternal.cn/posts/game-development-state-machine-pattern/)

### AI 工程与大模型生态
- [AI Agent 原理：Tool Calling、MCP 与 Skill](https://blog.timeeternal.cn/posts/ai-ecosystem-principles/)
- [AI 生态系统导读：从大模型到 Agent 工程实践](https://blog.timeeternal.cn/posts/ai-ecosystem-focused/)
- [AI 生态系统技术手册：模型原理、Agent 架构与部署](https://blog.timeeternal.cn/posts/ai-ecosystem-complete-guide-2026/)
- [2026 年 7 月 AI 大模型月报：从模型分档到智能体工作流](https://blog.timeeternal.cn/posts/2026-07-ai-monthly-report/)

### 行业观察
- [2025-2026 年游戏行业观察：技术、内容与发行](https://blog.timeeternal.cn/posts/gaming-industry-major-events-2025-2026/)
- [网易雷火观察：游戏研发、AI 工具与工程机械](https://blog.timeeternal.cn/posts/netease-leihuo-development-2025/)
- [《星绘友晴天》现状与市场前景分析 - 网易的生活模拟新尝试](https://blog.timeeternal.cn/posts/xinghuiyouqingtian-analysis/)

## 技术栈

- **框架与主题**：[Astro 5](https://astro.build/) + [Fuwari](https://github.com/saicaca/fuwari)
- **界面与样式**：Svelte 5、Tailwind CSS、Swup（无刷新页面切换）、PhotoSwipe（图片预览）
- **内容与检索**：Expressive Code（代码块增强）、KaTeX（数学公式）、[Pagefind](https://pagefind.app/)（静态全文搜索）
- **代码规范与部署**：TypeScript、Biome、pnpm、GitHub Actions 自动构建并部署至 GitHub Pages

## 本地开发

环境要求：Node.js 22+ 与 [pnpm](https://pnpm.io/)。

```bash
# 安装依赖
pnpm install

# 启动本地预览服务器
pnpm dev

# 新建文章（生成至 src/content/posts/）
pnpm new-post -- <slug>

# 类型检查与格式化
pnpm check
pnpm format

# 生产构建（Astro + Pagefind 索引）
pnpm build
pnpm preview
```

### 目录结构

```text
.
├── src/
│   ├── config.ts           # 站点、导航、个人资料与协议配置
│   ├── content/posts/      # 博客文章（Markdown）
│   └── content/spec/       # 独立页面（如 about.md）
├── public/
│   ├── images/             # 文章插图与封面资源
│   └── downloads/          # 文章配套源码与互动实验文件
├── scripts/new-post.js     # 新建文章脚手架脚本
└── .github/workflows/      # GitHub Pages 自动部署与检查工作流
```

推送到 `master` 分支后，`.github/workflows/deploy.yml` 会自动完成构建并发布到 [blog.timeeternal.cn](https://blog.timeeternal.cn)。

## 联系方式

- GitHub：[@TimeEternal](https://github.com/TimeEternal)
- X：[@YanweiWangxy](https://x.com/YanweiWangxy)
- Telegram：[@lavender_time](https://t.me/lavender_time)
- Steam：[TimeEternal](https://steamcommunity.com/profiles/76561198239949192/)

## 许可协议

- 博客原创文章采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可协议。
- 站点主题与代码基于 [Fuwari](https://github.com/saicaca/fuwari)，遵循 [MIT License](./LICENSE)。
