export interface SwupVisit {
	to: {
		url: string;
	};
}

export interface SwupHookOptions {
	before?: boolean;
	once?: boolean;
	priority?: number;
}

export interface SwupHooks {
	on: (
		hook: string,
		handler: (visit: SwupVisit) => void,
		options?: SwupHookOptions,
	) => void;
}

export interface SwupInstance {
	hooks: SwupHooks;
}

export interface PagefindClient {
	search: (query: string) => Promise<{
		results: Array<{
			data: () => Promise<SearchResult>;
		}>;
	}>;
	options?: (options: { excerptLength?: number }) => Promise<void>;
}

declare global {
	interface Window {
		swup?: SwupInstance;
		pagefind?: PagefindClient;
	}
}

export interface SearchResult {
	url: string;
	meta: {
		title: string;
	};
	excerpt: string;
	content?: string;
	word_count?: number;
	filters?: Record<string, unknown>;
	anchors?: Array<{
		element: string;
		id: string;
		text: string;
		location: number;
	}>;
	weighted_locations?: Array<{
		weight: number;
		balanced_score: number;
		location: number;
	}>;
	locations?: number[];
	raw_content?: string;
	raw_url?: string;
	sub_results?: SearchResult[];
}
