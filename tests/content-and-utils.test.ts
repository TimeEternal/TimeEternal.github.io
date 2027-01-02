import assert from "node:assert/strict";
import { beforeEach, describe, it } from "node:test";
import {
	clearContentCache,
	getCategoryList,
	getSortedPosts,
	getSortedPostsList,
	getTagList,
} from "../src/utils/content-utils.ts";
import {
	formatDateToYYYYMMDD,
	formatMonthDay,
	getUtcYear,
	toValidDate,
} from "../src/utils/date-utils.ts";
import {
	buildPostCatalog,
	filterPosts,
	groupPostsByYear,
	parseArchiveFilterParams,
} from "../src/utils/post-query.ts";
import {
	getCategoryUrl,
	getDir,
	getPostUrlBySlug,
	getTagUrl,
	normalizeCategoryName,
	pathsEqual,
} from "../src/utils/url-utils.ts";
import {
	__getCollectionCallCount,
	__resetCollectionCallCount,
	__setMockCollectionError,
	__setMockPosts,
	type MockPostEntry,
} from "./mock-astro-content.ts";

function createPostEntry(
	slug: string,
	overrides: Partial<MockPostEntry["data"]> = {},
): MockPostEntry {
	return {
		id: `${slug}.md`,
		slug,
		body: `# ${slug}\nBody content`,
		collection: "posts",
		data: {
			title: overrides.title ?? `Title ${slug}`,
			published: overrides.published ?? new Date("2026-05-01T00:00:00.000Z"),
			updated: overrides.updated,
			draft: overrides.draft ?? false,
			description: overrides.description ?? "",
			image: overrides.image ?? "",
			tags: overrides.tags ?? [],
			category: overrides.category ?? "",
			lang: overrides.lang ?? "zh_CN",
			prevTitle: "",
			prevSlug: "",
			nextTitle: "",
			nextSlug: "",
		},
	};
}

describe("date-utils", () => {
	it("formats UTC YYYY-MM-DD and MM-DD consistently across midnight boundaries", () => {
		const newYearUtc = new Date("2026-01-01T00:00:00.000Z");
		assert.equal(formatDateToYYYYMMDD(newYearUtc), "2026-01-01");
		assert.equal(formatMonthDay(newYearUtc), "01-01");
		assert.equal(getUtcYear(newYearUtc), 2026);
		assert.equal(formatMonthDay("2026-12-21T00:00:00.000Z"), "12-21");
	});

	it("rejects invalid date inputs with RangeError", () => {
		assert.throws(() => toValidDate("not-a-valid-date"), RangeError);
		assert.throws(() => formatDateToYYYYMMDD(new Date("invalid")), RangeError);
	});
});

describe("url-utils", () => {
	it("compares paths ignoring slashes, casing, query parameters, and hash fragments", () => {
		assert.equal(pathsEqual("/", "/?page=1"), true);
		assert.equal(pathsEqual("/", "/#toc"), true);
		assert.equal(pathsEqual("/Posts/Cpp20/", "posts/cpp20?ref=rss#top"), true);
		assert.equal(pathsEqual("/archive/", "/about/"), false);
	});

	it("normalizes post, tag, category, and directory URLs", () => {
		assert.equal(getPostUrlBySlug("/cpp20-cache/"), "/posts/cpp20-cache/");
		assert.equal(getTagUrl("  C++20  "), "/archive/?tag=C%2B%2B20");
		assert.equal(getTagUrl("   "), "/archive/");
		assert.equal(normalizeCategoryName("  Engine  "), "Engine");
		assert.equal(normalizeCategoryName(null), "");
		assert.equal(getCategoryUrl(""), "/archive/?uncategorized=true");
		assert.equal(
			getCategoryUrl("Uncategorized", "Uncategorized"),
			"/archive/?uncategorized=true",
		);
		assert.equal(
			getCategoryUrl("Game Dev", "Uncategorized"),
			"/archive/?category=Game%20Dev",
		);
		assert.equal(getDir("nested\\folder\\post.md"), "nested/folder/");
		assert.equal(getDir("flat-post.md"), "/");
	});
});

describe("post-query", () => {
	it("builds immutable sorted catalog with deterministic tie-breaking and deduplicated tags", () => {
		const rawAlpha = createPostEntry("alpha-post", {
			title: "Alpha",
			published: new Date("2026-06-10T00:00:00.000Z"),
			tags: ["C++20", " C++20 ", "Performance"],
			category: "  Systems ",
		});
		const rawBeta = createPostEntry("beta-post", {
			title: "Beta",
			published: new Date("2026-06-10T00:00:00.000Z"),
			tags: ["c++20", "AI"],
			category: null,
		});
		const rawOlder = createPostEntry("older-post", {
			title: "Older",
			published: new Date("2025-11-05T00:00:00.000Z"),
			tags: ["AI"],
			category: "   ",
		});
		const rawDraft = createPostEntry("draft-post", {
			title: "Draft",
			published: new Date("2026-12-01T00:00:00.000Z"),
			draft: true,
			tags: ["Secret"],
		});

		const catalog = buildPostCatalog([rawBeta, rawOlder, rawDraft, rawAlpha], {
			includeDrafts: false,
			uncategorizedLabel: "未分类",
			resolveCategoryUrl: (name) => getCategoryUrl(name, "未分类"),
		});

		assert.deepEqual(
			catalog.sortedPosts.map((p) => p.slug),
			["alpha-post", "beta-post", "older-post"],
		);

		// Verify input entries were not mutated in place
		assert.equal(rawAlpha.data.prevSlug, "");
		assert.equal(rawBeta.data.nextSlug, "");

		// Verify linked prev/next navigation chain
		assert.equal(catalog.sortedPosts[0].data.nextSlug, "");
		assert.equal(catalog.sortedPosts[0].data.prevSlug, "beta-post");
		assert.equal(catalog.sortedPosts[1].data.nextSlug, "alpha-post");
		assert.equal(catalog.sortedPosts[1].data.prevSlug, "older-post");
		assert.equal(catalog.sortedPosts[2].data.nextSlug, "beta-post");
		assert.equal(catalog.sortedPosts[2].data.prevSlug, "");

		// Verify duplicate tags on the same post are counted once
		assert.deepEqual(catalog.tags, [
			{ name: "AI", count: 2 },
			{ name: "C++20", count: 1 },
			{ name: "c++20", count: 1 },
			{ name: "Performance", count: 1 },
		]);

		assert.deepEqual(catalog.categories, [
			{
				name: "Systems",
				count: 1,
				url: "/archive/?category=Systems",
			},
			{
				name: "未分类",
				count: 2,
				url: "/archive/?uncategorized=true",
			},
		]);
	});

	it("preserves default filter props when URL query params are absent and supports predicates", () => {
		const fallbackCriteria = parseArchiveFilterParams(new URLSearchParams(""), {
			tags: ["AI"],
			categories: ["Research"],
		});
		assert.deepEqual(fallbackCriteria, {
			tags: ["AI"],
			categories: ["Research"],
			uncategorized: false,
		});

		const urlOverride = parseArchiveFilterParams(
			new URLSearchParams("tag=SLG&uncategorized=true"),
			{ tags: ["AI"], categories: ["Research"] },
		);
		assert.deepEqual(urlOverride, {
			tags: ["SLG"],
			categories: ["Research"],
			uncategorized: true,
		});

		const posts = [
			createPostEntry("p1", {
				published: new Date("2026-07-01T00:00:00.000Z"),
				tags: ["AI", "LLM"],
				category: "Research",
			}),
			createPostEntry("p2", {
				published: new Date("2025-03-15T00:00:00.000Z"),
				tags: ["SLG"],
				category: "",
			}),
		];

		const filtered = filterPosts(posts, {
			tags: ["AI"],
			predicate: (post) => post.slug === "p1",
		});
		assert.deepEqual(
			filtered.map((p) => p.slug),
			["p1"],
		);

		const grouped = groupPostsByYear(posts);
		assert.equal(grouped.length, 2);
		assert.equal(grouped[0].year, 2026);
		assert.equal(grouped[1].year, 2025);
	});
});

describe("content-utils single-flight memoization", () => {
	beforeEach(() => {
		clearContentCache();
		__resetCollectionCallCount();
		__setMockPosts([
			createPostEntry("post-2026", {
				title: "Post 2026",
				published: new Date("2026-08-01T00:00:00.000Z"),
				tags: ["Astro", "Performance"],
				category: "Architecture",
			}),
			createPostEntry("post-2025", {
				title: "Post 2025",
				published: new Date("2025-04-12T00:00:00.000Z"),
				tags: ["Svelte"],
				category: "",
			}),
		]);
	});

	it("coalesces concurrent content queries into a single getCollection fetch", async () => {
		const [sorted, list, tags, categories] = await Promise.all([
			getSortedPosts(),
			getSortedPostsList(),
			getTagList(),
			getCategoryList(),
		]);

		assert.equal(__getCollectionCallCount(), 1);
		assert.equal(sorted.length, 2);
		assert.equal(list.length, 2);
		assert.equal("body" in list[0], false);
		assert.equal(tags.length, 3);
		assert.equal(categories.length, 2);

		clearContentCache();
		await getTagList();
		assert.equal(__getCollectionCallCount(), 2);
	});

	it("evicts rejected catalog promises so subsequent calls recover cleanly", async () => {
		__setMockCollectionError(new Error("Transient disk error"));
		await assert.rejects(() => getSortedPosts(), /Transient disk error/);

		__setMockCollectionError(null);
		const recovered = await getSortedPosts();
		assert.equal(recovered.length, 2);
	});
});
