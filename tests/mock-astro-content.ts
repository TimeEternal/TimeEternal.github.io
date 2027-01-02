export interface MockPostEntry {
	id: string;
	slug: string;
	body: string;
	collection: "posts";
	data: {
		title: string;
		published: Date;
		updated?: Date;
		draft: boolean;
		description: string;
		image: string;
		tags: string[];
		category: string | null;
		lang: string;
		prevTitle: string;
		prevSlug: string;
		nextTitle: string;
		nextSlug: string;
	};
}

export type CollectionEntry<_TName extends string> = MockPostEntry;

let mockEntries: MockPostEntry[] = [];
let mockError: Error | null = null;
let collectionCallCount = 0;

export function __setMockPosts(entries: MockPostEntry[]): void {
	mockEntries = entries;
	mockError = null;
}

export function __setMockCollectionError(error: Error | null): void {
	mockError = error;
}

export function __resetCollectionCallCount(): void {
	collectionCallCount = 0;
}

export function __getCollectionCallCount(): number {
	return collectionCallCount;
}

export async function getCollection(
	_name: "posts",
	filter?: (entry: MockPostEntry) => boolean,
): Promise<MockPostEntry[]> {
	collectionCallCount++;
	await Promise.resolve();
	if (mockError) {
		throw mockError;
	}
	return filter ? mockEntries.filter(filter) : [...mockEntries];
}
