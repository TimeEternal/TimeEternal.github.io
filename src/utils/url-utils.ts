import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";

function stripQueryAndHash(rawPath: string): string {
	const queryIdx = rawPath.indexOf("?");
	const hashIdx = rawPath.indexOf("#");
	let end = rawPath.length;
	if (queryIdx !== -1 && queryIdx < end) end = queryIdx;
	if (hashIdx !== -1 && hashIdx < end) end = hashIdx;
	return rawPath.slice(0, end);
}

function normalizeComparablePath(rawPath: string): string {
	return stripQueryAndHash(rawPath)
		.trim()
		.replace(/\/+/g, "/")
		.replace(/^\/|\/$/g, "")
		.toLowerCase();
}

export function pathsEqual(path1: string, path2: string): boolean {
	return normalizeComparablePath(path1) === normalizeComparablePath(path2);
}

function joinUrl(...parts: string[]): string {
	return parts.join("/").replace(/\/+/g, "/");
}

function resolveBaseUrl(): string {
	const env = (import.meta as ImportMeta & { env?: { BASE_URL?: string } }).env;
	return env?.BASE_URL ?? "/";
}

export function normalizeCategoryName(
	category: string | null | undefined,
): string {
	return typeof category === "string" ? category.trim() : "";
}

export function getPostUrlBySlug(slug: string): string {
	const cleanSlug = slug.replace(/^\/+|\/+$/g, "");
	return url(`/posts/${cleanSlug}/`);
}

export function getTagUrl(tag: string | null | undefined): string {
	const normalized = typeof tag === "string" ? tag.trim() : "";
	if (!normalized) return url("/archive/");
	return url(`/archive/?tag=${encodeURIComponent(normalized)}`);
}

export function getCategoryUrl(
	category: string | null | undefined,
	uncategorizedLabel?: string,
): string {
	const normalized = normalizeCategoryName(category);
	const fallbackLabel = uncategorizedLabel ?? i18n(I18nKey.uncategorized);
	if (
		!normalized ||
		normalized.toLowerCase() === fallbackLabel.trim().toLowerCase()
	) {
		return url("/archive/?uncategorized=true");
	}
	return url(`/archive/?category=${encodeURIComponent(normalized)}`);
}

export function getDir(path: string): string {
	const normalized = path.replace(/\\/g, "/");
	const lastSlashIndex = normalized.lastIndexOf("/");
	if (lastSlashIndex < 0) {
		return "/";
	}
	return normalized.substring(0, lastSlashIndex + 1);
}

export function url(path: string): string {
	return joinUrl("", resolveBaseUrl(), path);
}
