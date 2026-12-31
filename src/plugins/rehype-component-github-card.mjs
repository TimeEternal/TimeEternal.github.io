/// <reference types="mdast" />
import { h } from "hastscript";

const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

/**
 * Creates a GitHub Card component.
 *
 * @param {Object} properties - The properties of the component.
 * @param {string} properties.repo - The GitHub repository in the format "owner/repo".
 * @param {import('mdast').RootContent[]} children - The children elements of the component.
 * @returns {import('mdast').Parent} The created GitHub Card component.
 */
export function GithubCardComponent(properties, children) {
	if (Array.isArray(children) && children.length !== 0)
		return h("div", { class: "hidden" }, [
			'Invalid directive. ("github" directive must be leaf type "::github{repo="owner/repo"}")',
		]);

	const repo = properties?.repo?.trim();
	if (!repo || !REPO_PATTERN.test(repo))
		return h(
			"div",
			{ class: "hidden" },
			'Invalid repository. ("repo" attribute must be in the format "owner/repo")',
		);

	const [owner, repoName] = repo.split("/");
	const cardUuid = `GC${Math.random().toString(36).slice(-6)}`; // Collisions are not important

	const nAvatar = h(`div#${cardUuid}-avatar`, { class: "gc-avatar" });
	const nLanguage = h(
		`span#${cardUuid}-language`,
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
		`div#${cardUuid}-description`,
		{ class: "gc-description" },
		"Waiting for api.github.com...",
	);

	const nStars = h(`div#${cardUuid}-stars`, { class: "gc-stars" }, "00K");
	const nForks = h(`div#${cardUuid}-forks`, { class: "gc-forks" }, "0K");
	const nLicense = h(`div#${cardUuid}-license`, { class: "gc-license" }, "0K");

	const encodedRepo = encodeURI(repo);
	const repoLabel = JSON.stringify(repo);
	const cardUuidLiteral = JSON.stringify(cardUuid);

	const nScript = h(
		`script#${cardUuid}-script`,
		{ type: "text/javascript", defer: true },
		`
      (() => {
        const cardId = ${cardUuidLiteral};
        const setText = (suffix, text) => {
          const el = document.getElementById(cardId + '-' + suffix);
          if (el) el.innerText = text;
        };
        const formatCompact = (value) =>
          Intl.NumberFormat('en-us', { notation: "compact", maximumFractionDigits: 1 })
            .format(value ?? 0)
            .replaceAll("\u202f", '');

        fetch('https://api.github.com/repos/${encodedRepo}', { referrerPolicy: "no-referrer" })
          .then(response => {
            if (!response.ok) throw new Error('HTTP ' + response.status);
            return response.json();
          })
          .then(data => {
            const cardEl = document.getElementById(cardId + '-card');
            if (!cardEl) return;
            setText('description', data.description?.replace(/:[a-zA-Z0-9_]+:/g, '') || "Description not set");
            setText('language', data.language || "");
            setText('forks', formatCompact(data.forks));
            setText('stars', formatCompact(data.stargazers_count));
            const avatarEl = document.getElementById(cardId + '-avatar');
            if (avatarEl && data.owner?.avatar_url) {
              avatarEl.style.backgroundImage = 'url(' + JSON.stringify(data.owner.avatar_url) + ')';
              avatarEl.style.backgroundColor = 'transparent';
            }
            setText('license', data.license?.spdx_id || "no-license");
            cardEl.classList.remove("fetch-waiting");
            console.log("[GITHUB-CARD] Loaded card for " + ${repoLabel} + " | " + cardId + ".");
          })
          .catch(() => {
            const c = document.getElementById(cardId + '-card');
            if (c) {
              c.classList.remove("fetch-waiting");
              c.classList.add("fetch-error");
            }
            setText('description', '前往 GitHub 查看仓库详情与最新动态');
            const infobarEl = document.getElementById(cardId + '-infobar');
            if (infobarEl) infobarEl.style.display = 'none';
            console.warn("[GITHUB-CARD] (Error) Loading card for " + ${repoLabel} + " | " + cardId + ".");
          });
      })();
    `,
	);

	return h(
		`a#${cardUuid}-card`,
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
			h(`div#${cardUuid}-infobar`, { class: "gc-infobar" }, [
				nStars,
				nForks,
				nLicense,
				nLanguage,
			]),
			nScript,
		],
	);
}
