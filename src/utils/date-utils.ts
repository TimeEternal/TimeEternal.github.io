export function toValidDate(value: Date | string | number): Date {
	if (value instanceof Date) {
		if (Number.isNaN(value.getTime())) {
			throw new RangeError("Invalid Date instance provided");
		}
		return value;
	}
	const parsed = new Date(value);
	if (Number.isNaN(parsed.getTime())) {
		throw new RangeError(`Invalid date value: ${String(value)}`);
	}
	return parsed;
}

export function getUtcYear(date: Date | string | number): number {
	return toValidDate(date).getUTCFullYear();
}

export function formatDateToYYYYMMDD(date: Date | string | number): string {
	const valid = toValidDate(date);
	const year = String(valid.getUTCFullYear()).padStart(4, "0");
	const month = String(valid.getUTCMonth() + 1).padStart(2, "0");
	const day = String(valid.getUTCDate()).padStart(2, "0");
	return `${year}-${month}-${day}`;
}

export function formatMonthDay(date: Date | string | number): string {
	const valid = toValidDate(date);
	const month = String(valid.getUTCMonth() + 1).padStart(2, "0");
	const day = String(valid.getUTCDate()).padStart(2, "0");
	return `${month}-${day}`;
}
