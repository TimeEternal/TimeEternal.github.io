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
- **代码规范与验证**：TypeScript（`--isolatedDeclarations`）、Biome、Node.js 内置测试运行器（`node:test`）、pnpm、GitHub Actions 自动构建并部署至 GitHub Pages

## 工程架构与性能优化 (Architecture & Performance)

```mermaid
flowchart LR
    subgraph Build["Build-Time Content & Markdown Pipeline"]
        CC["astro:content (posts)"] --> CU["content-utils.ts (Single-Flight Cache)"]
        CU --> PQ["post-query.ts (Pure Catalog & Filter Domain)"]
        MD["Markdown & Directives"] --> DP["directives.ts (Remark/Rehype Registry)"]
    end

    subgraph Runtime["Client-Side Interactive Runtime"]
        PQ --> AP["ArchivePanel.svelte (UTC Year Grouping)"]
        DP --> GC["GitHub Repo Cards (sessionStorage TTL Cache)"]
        PF["Pagefind Static Index"] --> SR["Search.svelte (120ms Debounce + 32-Entry LRU)"]
        VP["Scroll & Resize Events (passive)"] --> RAF["Layout.astro & TOC.astro (rAF Read/Write Batching)"]
    end
```

### 1. 纯函数领域模型与构建期 Single-Flight 缓存
- **纯函数文章目录与筛选模块（[`src/utils/post-query.ts`](./src/utils/post-query.ts)）**：将目录构建与归档检索解耦为与 Astro 运行时无关的纯函数——`buildPostCatalog` 在不修改原始输入对象的前提下完成草稿过滤、UTC 时间戳降序排列（同时间戳按 `slug` 确定性排序）、前后篇导航链（`prevSlug` / `nextSlug`）注入、无正文列表投影（`postsForList`）以及单篇文章内重复标签去重与大小写无关聚合；`parseArchiveFilterParams`、`filterPosts` 与 `groupPostsByYear` 统一处理 URL 查询参数、组件默认过滤属性与谓词筛选。
- **构建期 `getCollection("posts")` Single-Flight 记忆化（[`src/utils/content-utils.ts`](./src/utils/content-utils.ts)）**：`getSortedPosts`、`getSortedPostsList`、`getTagList` 与 `getCategoryList` 共享同一个 `loadPostCatalog()` Promise（生产构建无限期复用，开发模式 `250ms` TTL，异常自动驱逐缓存并可通过 `clearContentCache()` 重置），将原本分散在分页路由、侧边栏、标签/分类组件与 RSS 生成中的 **40+ 次集合查询与重复排序收敛为单次遍历**。

### 2. 声明式 Markdown / Rehype 指令注册表
- **统一类型化指令管线（[`src/plugins/directives.ts`](./src/plugins/directives.ts)）**：收拢原有的零散脚本插件，由 `parseDirectiveNode()` 为文档内所有指令节点分配递增序号（`data-directive-seq`）与自定义标题标记（`has-directive-label`），并通过 `createDirectiveComponents()` 向 [`astro.config.mjs`](./astro.config.mjs) 的 `rehype-components` 注入可扩展组件表：
  - **提示块（`AdmonitionComponent`）**：支持 `note`、`tip`、`important`、`caution`、`warning` 五类容器指令及 GitHub 风格 `> [!NOTE]` 语法，克隆标题 HAST 节点以避免原地变异。
  - **确定性 GitHub 仓库卡片（`GithubCardComponent`）**：通过 `buildGithubCardId(repo, sequence)` 基于 FNV-1a 哈希与文档序号生成稳定的 `GC-<hash>-<seq>` DOM ID（替代随机 ID，保证 SSG 输出可复现），并在浏览器端引入 `sessionStorage` 缓存（键前缀 `gh-card:v1:`，`30` 分钟 TTL）与降级提示，避免 Swup 无刷新切换时频繁触发 GitHub REST API 未认证速率限制。

### 3. 客户端运行时与渲染管线优化
- **Pagefind 搜索防抖与 LRU 缓存（[`src/components/Search.svelte`](./src/components/Search.svelte)）**：引入 `120ms` 输入防抖、单调递增 `requestId` 过期响应丢弃、单次最多 `20` 条结果并发水合、**32 条容量的 LRU 查询缓存**（回退/重复输入零网络开销即时命中），以及 `pagefind.js` 动态导入失败时的查询串重试机制。
- **被动监听与 `requestAnimationFrame` 读写分离（[`src/layouts/Layout.astro`](./src/layouts/Layout.astro)、[`src/components/widget/TOC.astro`](./src/components/widget/TOC.astro)）**：
  - 全局 `scroll` / `resize` 均采用 `{ passive: true }` 监听并通过 `requestAnimationFrame` 合并至 `syncViewportChrome()`，先一次性读取视口与正文几何信息，再批量写入阅读进度条 `scaleX`、返回顶部按钮、导航栏及 Banner 高度变量；代码块与表格横向溢出检测通过 `ResizeObserver` 先读后写批量更新属性，KaTeX 公式滚动条通过 `IntersectionObserver` 按需懒加载。
  - 目录自定义元素 `<table-of-contents>` 基于 `IntersectionObserver` 追踪可见章节，并在 `requestAnimationFrame` 回调 `syncActiveHeadingsAndScroll()` 中先集中采集 `getBoundingClientRect()` 布局指标，再统一更新激活类名、`aria-current="location"`、高亮指示器位置与平滑滚动偏移，彻底消除强制同步布局抖动（Forced Synchronous Layout Thrashing）。
- **UTC 一致性归档分组（[`src/components/ArchivePanel.svelte`](./src/components/ArchivePanel.svelte)、[`src/utils/date-utils.ts`](./src/utils/date-utils.ts)）**：统一使用 `getUtcYear`、`formatDateToYYYYMMDD` 与 `formatMonthDay` 提取 UTC 日历字段，避免跨时区构建或客户端水合时出现跨年/跨日偏移。

## 本地开发与验证 (Development & Testing)

环境要求：Node.js 22+ 与 [pnpm](https://pnpm.io/)。

```bash
# 安装依赖
pnpm install

# 启动本地开发预览服务器
pnpm dev

# 新建文章（脚手架生成至 src/content/posts/）
pnpm new-post -- <slug>

# 运行单元测试（12 项用例：覆盖日期/URL 工具、目录缓存与筛选、Markdown 指令渲染）
pnpm test

# Astro 模板诊断与 TypeScript isolatedDeclarations 严格类型检查
pnpm run check
pnpm run type-check

# Biome 代码检查与格式化
pnpm run lint
pnpm run format

# 生产构建（Astro 静态生成 + Pagefind 全文索引）与本地预览
pnpm run build
pnpm preview
```

贡献指南与自定义指令编写规范请参阅 [`CONTRIBUTING.md`](./CONTRIBUTING.md)。

### 目录结构

```text
.
├── src/
│   ├── components/         # Svelte 交互组件（Search / ArchivePanel）与 Astro 视图组件（TOC 等）
│   ├── config.ts           # 站点、导航、个人资料与协议配置
│   ├── content/posts/      # 博客文章（Markdown）
│   ├── content/spec/       # 独立页面（如 about.md）
│   ├── layouts/            # 全局页面骨架与视口滚动同步管线（Layout.astro）
│   ├── plugins/            # Remark/Rehype 指令注册表（directives.ts）与 Expressive Code 插件
│   └── utils/              # 纯函数目录查询（post-query.ts）、集合缓存（content-utils.ts）与日期/URL 工具
├── tests/                  # Node.js 单元测试套件与 TS 路径别名/astro:content 测试桩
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
