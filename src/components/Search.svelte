<script lang="ts">
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import Icon from "@iconify/svelte";
import { url } from "@utils/url-utils.ts";
import { onDestroy, tick } from "svelte";
import type { PagefindClient, SearchResult } from "@/global";

const SEARCH_DEBOUNCE_MS = 120;
const MAX_SEARCH_RESULTS = 20;
const MAX_CACHED_QUERIES = 32;

let keyword = "";
let activeQuery = "";
let result: SearchResult[] = [];
let status: "idle" | "loading" | "ready" | "error" = "idle";
let open = false;
let mobileInput: HTMLInputElement;
let desktopInput: HTMLInputElement;
let toggle: HTMLButtonElement;
let requestId = 0;
let loading: Promise<PagefindClient> | undefined;
let attempts = 0;
let debounceTimer: ReturnType<typeof setTimeout> | undefined;

const queryCache = new Map<string, SearchResult[]>();

const fakeResult: SearchResult[] = [
	{
		url: url("/"),
		meta: {
			title: "This Is a Fake Search Result",
		},
		excerpt:
			"Because the search cannot work in the <mark>dev</mark> environment.",
	},
	{
		url: url("/"),
		meta: {
			title: "If You Want to Test the Search",
		},
		excerpt: "Try running <mark>npm build && npm preview</mark> instead.",
	},
];

function clearPendingDebounce(): void {
	if (debounceTimer !== undefined) {
		clearTimeout(debounceTimer);
		debounceTimer = undefined;
	}
}

function getCachedResults(cacheKey: string): SearchResult[] | undefined {
	const cached = queryCache.get(cacheKey);
	if (!cached) return undefined;
	queryCache.delete(cacheKey);
	queryCache.set(cacheKey, cached);
	return cached;
}

function setCachedResults(cacheKey: string, items: SearchResult[]): void {
	if (queryCache.has(cacheKey)) {
		queryCache.delete(cacheKey);
	} else if (queryCache.size >= MAX_CACHED_QUERIES) {
		const oldestKey = queryCache.keys().next().value;
		if (oldestKey !== undefined) {
			queryCache.delete(oldestKey);
		}
	}
	queryCache.set(cacheKey, items);
}

async function loadIndex(): Promise<PagefindClient> {
	const script = url("/pagefind/pagefind.js");
	// A failed module import is cached by URL. Give retries a fresh URL.
	const source = attempts++ === 0 ? script : `${script}?retry=${attempts}`;
	const client: PagefindClient = await import(/* @vite-ignore */ source);
	await client.options?.({ excerptLength: 20 });
	return client;
}

function closePanel(): void {
	clearPendingDebounce();
	open = false;
	requestId++;
	activeQuery = "";
	status = "idle";
	result = [];
}

async function executeSearch(query: string, id: number): Promise<void> {
	const cacheKey = query.toLowerCase();
	const cached = getCachedResults(cacheKey);
	if (cached) {
		if (id !== requestId) return;
		activeQuery = query;
		result = cached;
		status = "ready";
		return;
	}

	try {
		let matches = fakeResult;
		if (import.meta.env.PROD) {
			loading ??= loadIndex().catch((error) => {
				loading = undefined;
				throw error;
			});
			const client = await loading;
			if (id !== requestId) return;
			const response = await client.search(query);
			if (id !== requestId) return;
			const boundedResults = response.results.slice(0, MAX_SEARCH_RESULTS);
			matches = await Promise.all(boundedResults.map((item) => item.data()));
		}
		if (id !== requestId) return;
		setCachedResults(cacheKey, matches);
		activeQuery = query;
		result = matches;
		status = "ready";
	} catch {
		if (id !== requestId) return;
		loading = undefined;
		status = "error";
	}
}

function scheduleSearch(
	value: string,
	desktop = false,
	immediate = false,
): void {
	clearPendingDebounce();
	const id = ++requestId;
	keyword = value;
	const query = value.trim();
	open = !desktop || Boolean(query);

	if (!query) {
		activeQuery = "";
		result = [];
		status = "idle";
		return;
	}

	const cached = getCachedResults(query.toLowerCase());
	if (cached) {
		activeQuery = query;
		result = cached;
		status = "ready";
		return;
	}

	status = "loading";
	if (immediate) {
		void executeSearch(query, id);
		return;
	}

	debounceTimer = setTimeout(() => {
		debounceTimer = undefined;
		void executeSearch(query, id);
	}, SEARCH_DEBOUNCE_MS);
}

function handleDesktopFocus(): void {
	const query = keyword.trim();
	if (!query) return;
	open = true;
	if (query === activeQuery && status === "ready") {
		return;
	}
	scheduleSearch(keyword, true, true);
}

async function togglePanel(): Promise<void> {
	if (open) {
		closePanel();
		return;
	}
	scheduleSearch(keyword, false, true);
	await tick();
	mobileInput.focus();
}

function dismiss(event: Event): void {
	if (!open) return;
	const inside = event
		.composedPath()
		.some(
			(node) =>
				node instanceof Element &&
				node.matches("#search-panel, #search-switch, #search-bar"),
		);
	if (!inside) closePanel();
}

function handleEscape(event: KeyboardEvent): void {
	if (!open || event.key !== "Escape") return;
	const control = toggle.offsetWidth ? toggle : desktopInput;
	control.focus();
	closePanel();
}

onDestroy(() => {
	clearPendingDebounce();
	requestId++;
});
</script>

<svelte:window on:keydown={handleEscape} on:click={dismiss} on:focusin={dismiss} />

<!-- search bar for desktop view -->
<div id="search-bar" class="hidden lg:flex transition-all items-center h-11 mr-2 rounded-lg
      bg-black/[0.04] hover:bg-black/[0.06] focus-within:bg-black/[0.06]
      dark:bg-white/5 dark:hover:bg-white/10 dark:focus-within:bg-white/10
">
    <Icon icon="material-symbols:search" class="absolute text-[1.25rem] pointer-events-none ml-3 transition my-auto text-black/30 dark:text-white/30"></Icon>
    <input placeholder="{i18n(I18nKey.search)}" aria-label={i18n(I18nKey.search)} bind:this={desktopInput}
           value={keyword} on:input={(event) => scheduleSearch(event.currentTarget.value, true)}
           on:focus={handleDesktopFocus} aria-controls="search-panel"
           class="transition-all pl-10 text-sm bg-transparent outline-0
         h-full w-40 active:w-60 focus:w-60 text-black/80 dark:text-white/90"
    >
</div>

<!-- toggle btn for phone/tablet view -->
<button on:click={togglePanel} bind:this={toggle} aria-label={i18n(I18nKey.search)} aria-expanded={open} aria-controls="search-panel" id="search-switch"
        class="btn-plain scale-animation lg:!hidden rounded-lg w-11 h-11 active:scale-90">
    <Icon icon="material-symbols:search" class="text-[1.25rem]"></Icon>
</button>

<!-- search panel -->
<div id="search-panel" class:float-panel-closed={!open} class="float-panel search-panel absolute md:w-[30rem]
top-20 left-4 md:left-[unset] right-4 shadow-2xl rounded-2xl p-2">

    <!-- search bar inside panel for phone/tablet -->
    <div id="search-bar-inside" class="flex relative lg:hidden transition-all items-center h-11 rounded-xl
      bg-black/[0.04] hover:bg-black/[0.06] focus-within:bg-black/[0.06]
      dark:bg-white/5 dark:hover:bg-white/10 dark:focus-within:bg-white/10
  ">
        <Icon icon="material-symbols:search" class="absolute text-[1.25rem] pointer-events-none ml-3 transition my-auto text-black/30 dark:text-white/30"></Icon>
        <input placeholder={i18n(I18nKey.search)} aria-label={i18n(I18nKey.search)} bind:this={mobileInput}
               value={keyword} on:input={(event) => scheduleSearch(event.currentTarget.value)}
               class="pl-10 absolute inset-0 text-sm bg-transparent outline-0
               w-full text-black/80 dark:text-white/90"
        >
    </div>

    <div role="status" class="text-sm text-75">
        {#if status === "loading"}
            <p class="p-3">{i18n(I18nKey.searching)}</p>
        {:else if status === "error"}
            <div class="flex items-center justify-between pl-3">{i18n(I18nKey.searchFailed)}
                <button class="btn-plain rounded-lg px-4 h-11" on:click={() => scheduleSearch(keyword, false, true)}>{i18n(I18nKey.retry)}</button>
            </div>
        {:else if status === "ready" && !result.length}
            <p class="p-3">{i18n(I18nKey.searchEmpty)}</p>
        {:else if status === "ready"}
            <span class="sr-only">{i18n(I18nKey.searchCount).replace("{count}", String(result.length))}</span>
        {:else if open}
            <p class="p-3">{i18n(I18nKey.searchHint)}</p>
        {/if}
    </div>
    {#each result as item}
        <a href={item.url} on:click={() => setTimeout(closePanel, 0)}
           class="transition first-of-type:mt-2 lg:first-of-type:mt-0 group block
       rounded-xl text-lg px-3 py-2 hover:bg-[var(--btn-plain-bg-hover)] active:bg-[var(--btn-plain-bg-active)]">
            <div class="transition text-90 inline-flex font-bold group-hover:text-[var(--primary)]">
                {item.meta.title}<Icon icon="fa6-solid:chevron-right" class="transition text-[0.75rem] translate-x-1 my-auto text-[var(--primary)]"></Icon>
            </div>
            <div class="transition text-sm text-75">
                {@html item.excerpt}
            </div>
        </a>
    {/each}
</div>

<style>
  #search-bar:focus-within, #search-bar-inside:focus-within {
    outline: 2px solid var(--primary);
    outline-offset: 2px;
  }
  .search-panel {
    max-height: calc(100vh - 100px);
    overflow-y: auto;
  }
</style>
