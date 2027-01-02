import fs from "node:fs";
import { registerHooks } from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import ts from "typescript";

const testsDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(testsDir, "..");
const srcRoot = path.join(repoRoot, "src");

const ALIAS_PREFIXES = [
	["@components/", path.join(srcRoot, "components")],
	["@assets/", path.join(srcRoot, "assets")],
	["@constants/", path.join(srcRoot, "constants")],
	["@utils/", path.join(srcRoot, "utils")],
	["@i18n/", path.join(srcRoot, "i18n")],
	["@layouts/", path.join(srcRoot, "layouts")],
	["@/", srcRoot],
];

function resolveWithExtension(candidatePath) {
	const candidates = [
		candidatePath,
		`${candidatePath}.ts`,
		`${candidatePath}.js`,
		`${candidatePath}.mjs`,
		path.join(candidatePath, "index.ts"),
		path.join(candidatePath, "index.js"),
	];
	for (const file of candidates) {
		if (fs.existsSync(file) && fs.statSync(file).isFile()) {
			return pathToFileURL(file).href;
		}
	}
	return null;
}

registerHooks({
	resolve(specifier, context, nextResolve) {
		if (specifier === "astro:content") {
			return {
				url: pathToFileURL(path.join(testsDir, "mock-astro-content.ts")).href,
				shortCircuit: true,
			};
		}

		for (const [prefix, targetBase] of ALIAS_PREFIXES) {
			if (specifier.startsWith(prefix)) {
				const rest = specifier.slice(prefix.length);
				const resolvedUrl = resolveWithExtension(path.join(targetBase, rest));
				if (resolvedUrl) {
					return { url: resolvedUrl, shortCircuit: true };
				}
			}
		}

		if (
			(specifier.startsWith("./") || specifier.startsWith("../")) &&
			context.parentURL?.startsWith("file:")
		) {
			const parentDir = path.dirname(fileURLToPath(context.parentURL));
			const resolvedUrl = resolveWithExtension(
				path.resolve(parentDir, specifier),
			);
			if (resolvedUrl) {
				return { url: resolvedUrl, shortCircuit: true };
			}
		}

		return nextResolve(specifier, context);
	},
	load(url, context, nextLoad) {
		if (url.startsWith("file:") && url.endsWith(".ts")) {
			const source = fs.readFileSync(fileURLToPath(url), "utf8");
			if (/\benum\s+[A-Za-z0-9_]+/.test(source)) {
				const transpiled = ts.transpileModule(source, {
					compilerOptions: {
						module: ts.ModuleKind.ESNext,
						target: ts.ScriptTarget.ES2022,
					},
					fileName: fileURLToPath(url),
				});
				return {
					format: "module",
					source: transpiled.outputText,
					shortCircuit: true,
				};
			}
		}
		return nextLoad(url, context);
	},
});
