import { type CollectionEntry, getCollection } from "astro:content";
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import {
	buildPostCatalog,
	type Category,
	type PostCatalog,
	type Tag,
} from "@utils/post-query";
import { getCategoryUrl } from "@utils/url-utils";

export type { Category, Tag };

export type PostForList = {
	slug: string;
	data: CollectionEntry<"posts">["data"];
};

const DEV_CACHE_TTL_MS = 250;

let cachedCatalogKey: string | null = null;
let cachedCatalogExpiresAt = 0;
let cachedCatalogPromise: Promise<
	PostCatalog<CollectionEntry<"posts">>
> | null = null;

function isProductionBuild(): boolean {
	const env = (import.meta as ImportMeta & { env?: { PROD?: boolean } }).env;
	return Boolean(env?.PROD);
}

export function clearContentCache(): void {
	cachedCatalogKey = null;
	cachedCatalogExpiresAt = 0;
	cachedCatalogPromise = null;
}

async function loadPostCatalog(): Promise<
	PostCatalog<CollectionEntry<"posts">>
> {
	const isProd = isProductionBuild();
	const includeDrafts = !isProd;
	const uncategorizedLabel = i18n(I18nKey.uncategorized);
	const cacheKey = `${includeDrafts ? "all" : "prod"}:${uncategorizedLabel}`;
	const now = Date.now();

	if (
		cachedCatalogPromise &&
		cachedCatalogKey === cacheKey &&
		now < cachedCatalogExpiresAt
	) {
		return cachedCatalogPromise;
	}

	cachedCatalogKey = cacheKey;
	cachedCatalogExpiresAt = isProd
		? Number.POSITIVE_INFINITY
		: now + DEV_CACHE_TTL_MS;
	cachedCatalogPromise = getCollection("posts")
		.then((entries) =>
			buildPostCatalog(entries, {
				includeDrafts,
				uncategorizedLabel,
				resolveCategoryUrl: (name) => getCategoryUrl(name, uncategorizedLabel),
			}),
		)
		.catch((error) => {
			if (cachedCatalogKey === cacheKey) {
				clearContentCache();
			}
			throw error;
		});

	return cachedCatalogPromise;
}

export async function getSortedPosts(): Promise<CollectionEntry<"posts">[]> {
	const catalog = await loadPostCatalog();
	return catalog.sortedPosts;
}

export async function getSortedPostsList(): Promise<PostForList[]> {
	const catalog = await loadPostCatalog();
	return catalog.postsForList;
}

export async function getTagList(): Promise<Tag[]> {
	const catalog = await loadPostCatalog();
	return catalog.tags;
}

export async function getCategoryList(): Promise<Category[]> {
	const catalog = await loadPostCatalog();
	return catalog.categories;
}
