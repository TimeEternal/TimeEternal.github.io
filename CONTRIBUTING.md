# Contributing

Thank you for your interest in contributing to `TimeEternal.github.io`!

## Before You Start

If you plan to make major architectural, feature, or visual changes, please open an issue or discussion first so we can align on scope and design direction.

### Environment Requirements

- **Node.js**: 22+
- **Package Manager**: [pnpm](https://pnpm.io/) (`pnpm@9` enforced via `preinstall`)

```bash
pnpm install
pnpm dev
```

## Authoring Posts & Custom Directives

Create a new post scaffold under `src/content/posts/` with:

```bash
pnpm new-post -- <slug>
```

### Frontmatter & UTC Date Semantics

- Post dates (`published`, optional `updated`) are formatted and grouped by UTC calendar fields via [`src/utils/date-utils.ts`](./src/utils/date-utils.ts) (`toValidDate`, `getUtcYear`, `formatDateToYYYYMMDD`, `formatMonthDay`) and [`src/utils/post-query.ts`](./src/utils/post-query.ts) (`groupPostsByYear`). Always use valid ISO/`YYYY-MM-DD` dates so archive grouping stays deterministic across server and client timezones.
- Duplicate tags on the same post are automatically trimmed and deduplicated during catalog construction in `buildPostCatalog()`.

### Admonitions & GitHub Cards ([`src/plugins/directives.ts`](./src/plugins/directives.ts))

All custom Markdown directives are parsed by `parseDirectiveNode()` and rendered through the typed registry `createDirectiveComponents()` wired into [`astro.config.mjs`](./astro.config.mjs):

1. **Admonitions (`note`, `tip`, `important`, `caution`, `warning`)** — supported via container directives (with optional bracketed custom titles) or GitHub-flavored alert blockquotes:

   ````markdown
   :::tip[Performance Tip]
   Batch all DOM geometry reads before mutating styles inside `requestAnimationFrame`.
   :::

   > [!WARNING]
   > Exported TypeScript symbols must declare explicit types to satisfy `--isolatedDeclarations`.
   ````

2. **GitHub Repository Cards (`github` leaf directive)** — renders an interactive repository card with deterministic `GC-<hash>-<seq>` DOM IDs (`buildGithubCardId`) and a 30-minute `sessionStorage` cache (`gh-card:v1:<owner/repo>`) to prevent GitHub REST API rate-limit exhaustion across Swup page transitions:

   ````markdown
   ::github{repo="TimeEternal/dnf-helper"}
   ````

   > Note: `::github` must be a leaf directive (`::github{repo="owner/repo"}`) with a valid `owner/repo` slug; container blocks or malformed slugs render as hidden fallback nodes.

3. **Extending Custom Directives** — register new Rehype directive components by passing a `customComponents` map to `createDirectiveComponents(customComponents)` in [`astro.config.mjs`](./astro.config.mjs) (or adding built-ins in [`src/plugins/directives.ts`](./src/plugins/directives.ts)) and adding unit tests in [`tests/directives.test.ts`](./tests/directives.test.ts).

## Engineering & Architecture Guidelines

- **Keep Domain Logic Pure**: Place post sorting, tag/category aggregation, query-parameter parsing, and archive filtering in [`src/utils/post-query.ts`](./src/utils/post-query.ts) without importing `astro:content` directly. Astro Content Collection single-flight memoization belongs in [`src/utils/content-utils.ts`](./src/utils/content-utils.ts).
- **Isolated Declarations (`--isolatedDeclarations`)**: Every exported function, constant, and type in `.ts` modules must include explicit parameter and return type annotations so `pnpm run type-check` passes cleanly.
- **Zero Layout Thrashing on Client Paths**: When touching scroll, resize, or TOC observers ([`src/layouts/Layout.astro`](./src/layouts/Layout.astro), [`src/components/widget/TOC.astro`](./src/components/widget/TOC.astro)), use `{ passive: true }` listeners, coalesce work in `requestAnimationFrame`, and complete all layout reads (`getBoundingClientRect`, `scrollWidth`, `clientHeight`) before performing any DOM/style writes.

## Pre-PR Verification & Submitting Code

Keep each pull request focused on a single purpose and follow [Conventional Commits](https://www.conventionalcommits.org/) (for example: `feat(search): ...`, `fix(toc): ...`, `docs: ...`).

Before opening a PR, run the full local verification suite:

```bash
# 1. Biome lint & formatting checks across ./src
pnpm run lint
pnpm run format

# 2. TypeScript --isolatedDeclarations check & Astro/Svelte template diagnostics
pnpm run type-check
pnpm run check

# 3. Unit test suite (12 tests covering date/url utils, post-query, single-flight cache, and directives)
pnpm test

# 4. Production static build + Pagefind search index generation
pnpm run build
```
