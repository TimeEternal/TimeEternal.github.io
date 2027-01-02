import { getUtcYear, toValidDate } from "./date-utils";
import { normalizeCategoryName } from "./url-utils";

export interface PostFrontmatterLike {
	title: string;
	published: Date | string;
	draft?: boolean;
	tags: string[];
	category?: string | null;
	prevTitle?: string;
	prevSlug?: string;
	nextTitle?: string;
	nextSlug?: string;
}

export interface PostEntryLike<
	TData extends PostFrontmatterLike = PostFrontmatterLike,
> {
	slug: string;
	data: TData;
}

export interface ArchivePostSummary {
	slug: string;
	data: {
		title: string;
		tags: string[];
		category?: string | null;
		published: Date | string;
	};
}

export interface PostFilterCriteria<
	TPost extends ArchivePostSummary = ArchivePostSummary,
> {
	tags?: readonly string[];
	categories?: readonly string[];
	uncategorized?: boolean;
	predicate?: (post: TPost) => boolean;
}

export interface ArchiveFilterDefaults {
	tags?: readonly string[];
	categories?: readonly string[];
	uncategorized?: boolean;
}

export interface YearPostGroup<
	TPost extends ArchivePostSummary = ArchivePostSummary,
> {
	year: number;
	posts: TPost[];
}

export type Tag = {
	name: string;
	count: number;
};

export type Category = {
	name: string;
	count: number;
	url: string;
};

export interface BuildPostCatalogOptions {
	includeDrafts: boolean;
	uncategorizedLabel: string;
	resolveCategoryUrl: (categoryName: string) => string;
}

export interface PostCatalog<TEntry extends PostEntryLike> {
	sortedPosts: TEntry[];
	postsForList: Array<{ slug: string; data: TEntry["data"] }>;
	tags: Tag[];
	categories: Category[];
}

function compareCaseInsensitive(a: string, b: string): number {
	const folded = a.toLowerCase().localeCompare(b.toLowerCase(), "en");
	if (folded !== 0) return folded;
	return a < b ? -1 : a > b ? 1 : 0;
}

function normalizeNonEmptyList(
	values: readonly string[] | undefined,
): string[] {
	if (!values || values.length === 0) return [];
	const normalized: string[] = [];
	for (const raw of values) {
		const trimmed = raw.trim();
		if (trimmed) normalized.push(trimmed);
	}
	return normalized;
}

export function buildPostCatalog<TEntry extends PostEntryLike>(
	entries: readonly TEntry[],
	options: BuildPostCatalogOptions,
): PostCatalog<TEntry> {
	const decorated: Array<{ entry: TEntry; timestamp: number }> = [];
	for (const entry of entries) {
		if (!options.includeDrafts && entry.data.draft === true) {
			continue;
		}
		decorated.push({
			entry,
			timestamp: toValidDate(entry.data.published).getTime(),
		});
	}

	decorated.sort((a, b) => {
		const diff = b.timestamp - a.timestamp;
		if (diff !== 0) return diff;
		return a.entry.slug.localeCompare(b.entry.slug);
	});

	const total = decorated.length;
	const sortedPosts = new Array<TEntry>(total);
	const postsForList = new Array<{ slug: string; data: TEntry["data"] }>(total);
	const tagCounts = new Map<string, number>();
	const categoryCounts = new Map<string, number>();
	const fallbackCategory = options.uncategorizedLabel.trim() || "Uncategorized";

	for (let i = 0; i < total; i++) {
		const current = decorated[i].entry;
		const newer = i > 0 ? decorated[i - 1].entry : undefined;
		const older = i + 1 < total ? decorated[i + 1].entry : undefined;

		const linkedData = {
			...current.data,
			nextSlug: newer ? newer.slug : "",
			nextTitle: newer ? newer.data.title : "",
			prevSlug: older ? older.slug : "",
			prevTitle: older ? older.data.title : "",
		} as TEntry["data"];

		const linkedEntry = Object.assign(
			Object.create(Object.getPrototypeOf(current)),
			current,
			{ data: linkedData },
		) as TEntry;

		sortedPosts[i] = linkedEntry;
		postsForList[i] = {
			slug: linkedEntry.slug,
			data: linkedData,
		};

		if (Array.isArray(linkedData.tags)) {
			const seenInPost = new Set<string>();
			for (const rawTag of linkedData.tags) {
				const tag = rawTag.trim();
				if (!tag || seenInPost.has(tag)) continue;
				seenInPost.add(tag);
				tagCounts.set(tag, (tagCounts.get(tag) ?? 0) + 1);
			}
		}

		const categoryKey =
			normalizeCategoryName(linkedData.category) || fallbackCategory;
		categoryCounts.set(categoryKey, (categoryCounts.get(categoryKey) ?? 0) + 1);
	}

	const tags: Tag[] = Array.from(tagCounts.keys())
		.sort(compareCaseInsensitive)
		.map((name) => ({
			name,
			count: tagCounts.get(name) ?? 0,
		}));

	const categories: Category[] = Array.from(categoryCounts.keys())
		.sort(compareCaseInsensitive)
		.map((name) => ({
			name,
			count: categoryCounts.get(name) ?? 0,
			url: options.resolveCategoryUrl(name),
		}));

	return {
		sortedPosts,
		postsForList,
		tags,
		categories,
	};
}

export function parseArchiveFilterParams(
	searchParams: URLSearchParams,
	defaults?: ArchiveFilterDefaults,
): PostFilterCriteria {
	const tags = searchParams.has("tag")
		? normalizeNonEmptyList(searchParams.getAll("tag"))
		: normalizeNonEmptyList(defaults?.tags);
	const categories = searchParams.has("category")
		? normalizeNonEmptyList(searchParams.getAll("category"))
		: normalizeNonEmptyList(defaults?.categories);
	const rawUncategorized = searchParams
		.get("uncategorized")
		?.trim()
		.toLowerCase();
	const uncategorized = searchParams.has("uncategorized")
		? rawUncategorized !== "false" &&
			rawUncategorized !== "0" &&
			rawUncategorized !== ""
		: Boolean(defaults?.uncategorized);

	return {
		tags,
		categories,
		uncategorized,
	};
}

export function filterPosts<TPost extends ArchivePostSummary>(
	posts: readonly TPost[],
	criteria: PostFilterCriteria<TPost>,
): TPost[] {
	const tagSet = new Set(normalizeNonEmptyList(criteria.tags));
	const categorySet = new Set(normalizeNonEmptyList(criteria.categories));
	const requireUncategorized = Boolean(criteria.uncategorized);
	const predicate = criteria.predicate;

	if (
		tagSet.size === 0 &&
		categorySet.size === 0 &&
		!requireUncategorized &&
		!predicate
	) {
		return [...posts];
	}

	return posts.filter((post) => {
		if (tagSet.size > 0) {
			const postTags = post.data.tags;
			if (
				!Array.isArray(postTags) ||
				!postTags.some((tag) => tagSet.has(tag.trim()))
			) {
				return false;
			}
		}

		const normalizedCategory = normalizeCategoryName(post.data.category);
		if (categorySet.size > 0 && !categorySet.has(normalizedCategory)) {
			return false;
		}

		if (requireUncategorized && normalizedCategory !== "") {
			return false;
		}

		if (predicate && !predicate(post)) {
			return false;
		}

		return true;
	});
}

export function groupPostsByYear<TPost extends ArchivePostSummary>(
	posts: readonly TPost[],
): YearPostGroup<TPost>[] {
	const grouped = new Map<number, TPost[]>();
	for (const post of posts) {
		const year = getUtcYear(post.data.published);
		const bucket = grouped.get(year);
		if (bucket) {
			bucket.push(post);
		} else {
			grouped.set(year, [post]);
		}
	}

	return Array.from(grouped.entries())
		.sort(([yearA], [yearB]) => yearB - yearA)
		.map(([year, yearPosts]) => ({
			year,
			posts: yearPosts,
		}));
}
