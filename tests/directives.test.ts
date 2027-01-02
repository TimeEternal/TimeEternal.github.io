import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { Element } from "hast";
import { h } from "hastscript";
import type { Root } from "mdast";
import {
	ADMONITION_TYPES,
	AdmonitionComponent,
	buildGithubCardId,
	createDirectiveComponents,
	GithubCardComponent,
	parseDirectiveNode,
} from "../src/plugins/directives.ts";

describe("directives plugin", () => {
	it("generates deterministic GitHub card IDs normalized by repo and sequence", () => {
		const idA = buildGithubCardId("TimeEternal/dnf-helper", 0);
		const idB = buildGithubCardId("timeeternal/DNF-HELPER", "0");
		const idNext = buildGithubCardId("TimeEternal/dnf-helper", 1);

		assert.equal(idA, idB);
		assert.notEqual(idA, idNext);
		assert.match(idA, /^GC-[a-z0-9]+-0$/);
	});

	it("renders admonitions without mutating input label AST nodes", () => {
		const originalLabel = h("p", "Custom Warning Label");
		const bodyParagraph = h("p", "Body details");

		const rendered = AdmonitionComponent(
			{ "has-directive-label": true },
			[originalLabel, bodyParagraph],
			"warning",
		);

		assert.equal(originalLabel.tagName, "p");
		assert.equal(rendered.tagName, "blockquote");
		assert.deepEqual(rendered.properties.className, [
			"admonition",
			"bdm-warning",
		]);

		const titleSpan = rendered.children[0] as Element;
		const clonedLabel = titleSpan.children[0] as Element;
		assert.equal(clonedLabel.tagName, "div");
	});

	it("validates GitHub card directive arguments and builds sessionStorage-cached card markup", () => {
		const invalidNonLeaf = GithubCardComponent({}, [h("p", "unexpected")]);
		assert.deepEqual(invalidNonLeaf.properties.className, ["hidden"]);

		const invalidRepo = GithubCardComponent(
			{ repo: "bad repo/name/extra" },
			[],
		);
		assert.deepEqual(invalidRepo.properties.className, ["hidden"]);

		const card = GithubCardComponent(
			{ repo: "TimeEternal/dnf-helper", dataDirectiveSeq: "2" },
			[],
		);
		const expectedId = buildGithubCardId("TimeEternal/dnf-helper", 2);
		assert.equal(card.tagName, "a");
		assert.equal(card.properties.id, `${expectedId}-card`);
		assert.equal(
			card.properties.href,
			"https://github.com/TimeEternal/dnf-helper",
		);
	});

	it("assigns per-document sequence attributes and supports custom directive components", () => {
		const tree = {
			type: "root",
			children: [
				{
					type: "leafDirective",
					name: "github",
					attributes: { repo: "TimeEternal/dnf-helper" },
					children: [],
				},
				{
					type: "containerDirective",
					name: "note",
					attributes: {},
					children: [
						{
							type: "paragraph",
							data: { directiveLabel: true },
							children: [{ type: "text", value: "Architecture Note" }],
						},
					],
				},
			],
		} as unknown as Root;

		const transform = parseDirectiveNode();
		transform(tree);

		const firstDirective = tree.children[0] as unknown as {
			data: { hName: string; hProperties: Record<string, unknown> };
		};
		const secondDirective = tree.children[1] as unknown as {
			data: { hName: string; hProperties: Record<string, unknown> };
		};

		assert.equal(firstDirective.data.hName, "github");
		assert.equal(firstDirective.data.hProperties.dataDirectiveSeq, "0");
		assert.equal(secondDirective.data.hName, "note");
		assert.equal(secondDirective.data.hProperties.dataDirectiveSeq, "1");
		assert.equal(
			Boolean(secondDirective.data.hProperties["has-directive-label"]),
			true,
		);

		const registry = createDirectiveComponents({
			series: (props) =>
				h("aside", { class: "post-series" }, String(props.name ?? "")),
		});
		for (const type of ADMONITION_TYPES) {
			assert.equal(typeof registry[type], "function");
		}
		assert.equal(typeof registry.github, "function");
		assert.equal(typeof registry.series, "function");
	});
});
