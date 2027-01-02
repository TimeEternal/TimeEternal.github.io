import type { Element, ElementContent, Properties } from "hast";
import { h } from "hastscript";
import type { Root } from "mdast";
import { visit } from "unist-util-visit";

export const ADMONITION_TYPES: readonly [
	"note",
	"tip",
	"important",
	"caution",
	"warning",
] = ["note", "tip", "important", "caution", "warning"] as const;

export type AdmonitionType = (typeof ADMONITION_TYPES)[number];

export type DirectiveProperties = Record<string, unknown>;

export type RehypeDirectiveComponent = (
	properties: DirectiveProperties,
	children: ElementContent[],
) => Element;

const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const DIRECTIVE_SEQ_ATTR = "data-directive-seq";

function hashRepoSlug(value: string): string {
	let hash = 2166136261;
	for (let i = 0; i < value.length; i++) {
		hash ^= value.charCodeAt(i);
		hash = Math.imul(hash, 16777619);
	}
	return (hash >>> 0).toString(36);
}

export function buildGithubCardId(
	repo: string,
	sequence?: number | string,
): string {
	const rawSequence = sequence ?? 0;
	const parsed =
		typeof rawSequence === "number"
			? rawSequence
			: Number.parseInt(String(rawSequence), 10);
	const safeSeq = Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
	return `GC-${hashRepoSlug(repo.toLowerCase())}-${safeSeq}`;
}

export function AdmonitionComponent(
	properties: DirectiveProperties,
	children: ElementContent[],
	type: AdmonitionType,
): Element {
	if (!Array.isArray(children) || children.length === 0) {
		return h(
			"div",
			{ class: "hidden" },
			'Invalid admonition directive. (Admonition directives must be of block type ":::note{name="name"} <content> :::")',
		);
	}

	let labelNode: ElementContent | string = type.toUpperCase();
	let contentChildren = children;

	if (properties?.["has-directive-label"] || properties?.hasDirectiveLabel) {
		const firstChild = children[0];
		contentChildren = children.slice(1);
		if (firstChild && firstChild.type === "element") {
			labelNode = {
				...firstChild,
				tagName: "div",
			};
		} else if (firstChild) {
			labelNode = firstChild;
		}
	}

	return h("blockquote", { class: `admonition bdm-${type}` }, [
		h("span", { class: "bdm-title" }, labelNode),
		...contentChildren,
	]);
}

export function GithubCardComponent(
	properties: DirectiveProperties,
	children: ElementContent[],
): Element {
	if (Array.isArray(children) && children.length !== 0) {
		return h("div", { class: "hidden" }, [
			'Invalid directive. ("github" directive must be leaf type "::github{repo="owner/repo"}")',
		]);
	}

	const rawRepo = properties?.repo;
	const repo = typeof rawRepo === "string" ? rawRepo.trim() : "";
	if (!repo || !REPO_PATTERN.test(repo)) {
		return h(
			"div",
			{ class: "hidden" },
			'Invalid repository. ("repo" attribute must be in the format "owner/repo")',
		);
	}

	const [owner, repoName] = repo.split("/");
	const rawSeq =
		properties?.[DIRECTIVE_SEQ_ATTR] ?? properties?.dataDirectiveSeq ?? 0;
	const cardId = buildGithubCardId(
		repo,
		typeof rawSeq === "number" || typeof rawSeq === "string" ? rawSeq : 0,
	);

	const nAvatar = h(`div#${cardId}-avatar`, { class: "gc-avatar" });
	const nLanguage = h(
		`span#${cardId}-language`,
		{ class: "gc-language" },
		"Waiting...",
	);

	const nTitle = h("div", { class: "gc-titlebar" }, [
		h("div", { class: "gc-titlebar-left" }, [
			h("div", { class: "gc-owner" }, [
				nAvatar,
				h("div", { class: "gc-user" }, owner),
			]),
			h("div", { class: "gc-divider" }, "/"),
			h("div", { class: "gc-repo" }, repoName),
		]),
		h("div", { class: "github-logo" }),
	]);

	const nDescription = h(
		`div#${cardId}-description`,
		{ class: "gc-description" },
		"Waiting for api.github.com...",
	);

	const nStars = h(`div#${cardId}-stars`, { class: "gc-stars" }, "0");
	const nForks = h(`div#${cardId}-forks`, { class: "gc-forks" }, "0");
	const nLicense = h(`div#${cardId}-license`, { class: "gc-license" }, "...");

	const encodedRepo = encodeURI(repo);
	const repoLabel = JSON.stringify(repo);
	const cardIdLiteral = JSON.stringify(cardId);

	const nScript = h(
		`script#${cardId}-script`,
		{ type: "text/javascript", defer: true },
		`
      (() => {
        const cardId = ${cardIdLiteral};
        const repoKey = ${repoLabel};
        const cacheKey = "gh-card:v1:" + repoKey.toLowerCase();
        const cacheTtlMs = 1800000;
        const setText = (suffix, text) => {
          const el = document.getElementById(cardId + "-" + suffix);
          if (el) el.innerText = text;
        };
        const formatCompact = (value) =>
          Intl.NumberFormat("en-us", { notation: "compact", maximumFractionDigits: 1 })
            .format(value ?? 0)
            .replaceAll("\\u202f", "");
        const renderData = (data) => {
          const cardEl = document.getElementById(cardId + "-card");
          if (!cardEl) return;
          setText("description", data.description?.replace(/:[a-zA-Z0-9_]+:/g, "") || "Description not set");
          setText("language", data.language || "");
          setText("forks", formatCompact(data.forks));
          setText("stars", formatCompact(data.stargazers_count));
          const avatarEl = document.getElementById(cardId + "-avatar");
          if (avatarEl && data.owner?.avatar_url) {
            avatarEl.style.backgroundImage = "url(" + JSON.stringify(data.owner.avatar_url) + ")";
            avatarEl.style.backgroundColor = "transparent";
          }
          setText("license", data.license?.spdx_id || "no-license");
          cardEl.classList.remove("fetch-waiting");
        };
        try {
          const rawCached = sessionStorage.getItem(cacheKey);
          if (rawCached) {
            const parsed = JSON.parse(rawCached);
            if (parsed && Date.now() - parsed.ts < cacheTtlMs && parsed.data) {
              renderData(parsed.data);
              return;
            }
          }
        } catch {}
        fetch("https://api.github.com/repos/${encodedRepo}", { referrerPolicy: "no-referrer" })
          .then((response) => {
            if (!response.ok) throw new Error("HTTP " + response.status);
            return response.json();
          })
          .then((data) => {
            try {
              sessionStorage.setItem(cacheKey, JSON.stringify({ ts: Date.now(), data }));
            } catch {}
            renderData(data);
          })
          .catch(() => {
            const cardEl = document.getElementById(cardId + "-card");
            if (cardEl) {
              cardEl.classList.remove("fetch-waiting");
              cardEl.classList.add("fetch-error");
            }
            setText("description", "前往 GitHub 查看仓库详情与最新动态");
            const infobarEl = document.getElementById(cardId + "-infobar");
            if (infobarEl) infobarEl.style.display = "none";
          });
      })();
    `,
	);

	return h(
		`a#${cardId}-card`,
		{
			class: "card-github fetch-waiting no-styling",
			href: `https://github.com/${encodedRepo}`,
			target: "_blank",
			rel: "noopener noreferrer",
			repo,
		},
		[
			nTitle,
			nDescription,
			h(`div#${cardId}-infobar`, { class: "gc-infobar" }, [
				nStars,
				nForks,
				nLicense,
				nLanguage,
			]),
			nScript,
		],
	);
}

export function createDirectiveComponents(
	customComponents?: Record<string, RehypeDirectiveComponent>,
): Record<string, RehypeDirectiveComponent> {
	const admonitionEntries = Object.fromEntries(
		ADMONITION_TYPES.map((type) => [
			type,
			(properties: DirectiveProperties, children: ElementContent[]) =>
				AdmonitionComponent(properties, children, type),
		]),
	) as Record<AdmonitionType, RehypeDirectiveComponent>;

	return {
		github: GithubCardComponent,
		...admonitionEntries,
		...(customComponents ?? {}),
	};
}

interface DirectiveAstNode {
	type: string;
	name?: string;
	attributes?: Record<string, string | boolean | undefined> | null;
	children?: Array<{
		data?: {
			directiveLabel?: boolean;
		};
	}>;
	data?: {
		hName?: string;
		hProperties?: Properties;
	};
}

export function parseDirectiveNode(): (tree: Root) => void {
	return (tree: Root): void => {
		let directiveSequence = 0;
		visit(tree, (rawNode) => {
			const node = rawNode as unknown as DirectiveAstNode;
			if (
				node.type !== "containerDirective" &&
				node.type !== "leafDirective" &&
				node.type !== "textDirective"
			) {
				return;
			}

			const attributes: Record<string, string | boolean | undefined> = {
				...(node.attributes ?? {}),
				[DIRECTIVE_SEQ_ATTR]: String(directiveSequence++),
			};

			if (
				Array.isArray(node.children) &&
				node.children.length > 0 &&
				node.children[0]?.data?.directiveLabel
			) {
				attributes["has-directive-label"] = true;
			}

			const hast = h(node.name ?? "div", attributes);
			node.data = {
				...(node.data ?? {}),
				hName: hast.tagName,
				hProperties: hast.properties,
			};
		});
	};
}
