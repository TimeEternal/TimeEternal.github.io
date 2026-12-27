/* This is a script to create a new post markdown file with front-matter */

import fs from "node:fs";
import path from "node:path";

function getDate() {
	const today = new Date();
	const year = today.getFullYear();
	const month = String(today.getMonth() + 1).padStart(2, "0");
	const day = String(today.getDate()).padStart(2, "0");

	return `${year}-${month}-${day}`;
}

const args = process.argv.slice(2);

if (args.length === 0 || !args[0].trim()) {
	console.error(`Error: No filename argument provided
Usage: pnpm new-post -- <filename>`);
	process.exit(1);
}

const rawName = args[0].trim();
const fileExtensionRegex = /\.(md|mdx)$/i;
const fileName = fileExtensionRegex.test(rawName) ? rawName : `${rawName}.md`;

const targetDir = path.resolve("./src/content/posts");
const fullPath = path.resolve(targetDir, fileName);
const relativePath = path.relative(targetDir, fullPath);

if (
	!relativePath ||
	relativePath.startsWith("..") ||
	path.isAbsolute(relativePath)
) {
	console.error(
		`Error: Target path "${fileName}" must stay inside src/content/posts/`,
	);
	process.exit(1);
}

if (fs.existsSync(fullPath)) {
	console.error(`Error: File ${fullPath} already exists`);
	process.exit(1);
}

const title = path.basename(rawName, path.extname(rawName));
const content = `---
title: ${JSON.stringify(title)}
published: ${getDate()}
description: ''
image: ''
tags: []
category: ''
draft: false
lang: ''
---
`;

try {
	fs.mkdirSync(path.dirname(fullPath), { recursive: true });
	fs.writeFileSync(fullPath, content, "utf8");
	console.log(`Post ${fullPath} created`);
} catch (error) {
	const message = error instanceof Error ? error.message : String(error);
	console.error(`Error: Failed to create post ${fullPath}: ${message}`);
	process.exit(1);
}
