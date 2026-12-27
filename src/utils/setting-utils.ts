import {
	AUTO_MODE,
	DARK_MODE,
	DEFAULT_THEME,
	LIGHT_MODE,
} from "@constants/constants.ts";
import { expressiveCodeConfig } from "@/config";
import type { LIGHT_DARK_MODE } from "@/types/config";

const FALLBACK_HUE = 250;

function readStorage(key: string): string | null {
	try {
		return localStorage.getItem(key);
	} catch {
		return null;
	}
}

function writeStorage(key: string, value: string): void {
	try {
		localStorage.setItem(key, value);
	} catch {
		// Ignore storage errors (e.g. private browsing / restricted storage)
	}
}

function isValidTheme(value: string | null): value is LIGHT_DARK_MODE {
	return value === LIGHT_MODE || value === DARK_MODE || value === AUTO_MODE;
}

export function getDefaultHue(): number {
	const configCarrier = document.getElementById("config-carrier");
	const parsed = Number.parseInt(configCarrier?.dataset.hue ?? "", 10);
	return Number.isNaN(parsed) ? FALLBACK_HUE : parsed;
}

export function getHue(): number {
	const stored = readStorage("hue");
	if (stored !== null) {
		const parsed = Number.parseInt(stored, 10);
		if (!Number.isNaN(parsed)) {
			return parsed;
		}
	}
	return getDefaultHue();
}

export function setHue(hue: number): void {
	writeStorage("hue", String(hue));
	document.documentElement.style.setProperty("--hue", String(hue));
}

export function applyThemeToDocument(theme: LIGHT_DARK_MODE): void {
	switch (theme) {
		case LIGHT_MODE:
			document.documentElement.classList.remove("dark");
			break;
		case DARK_MODE:
			document.documentElement.classList.add("dark");
			break;
		case AUTO_MODE:
			if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
				document.documentElement.classList.add("dark");
			} else {
				document.documentElement.classList.remove("dark");
			}
			break;
	}

	// Set the theme for Expressive Code
	document.documentElement.setAttribute(
		"data-theme",
		expressiveCodeConfig.theme,
	);
}

export function setTheme(theme: LIGHT_DARK_MODE): void {
	writeStorage("theme", theme);
	applyThemeToDocument(theme);
}

export function getStoredTheme(): LIGHT_DARK_MODE {
	const stored = readStorage("theme");
	return isValidTheme(stored) ? stored : DEFAULT_THEME;
}
