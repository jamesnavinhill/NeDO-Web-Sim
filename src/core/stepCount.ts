import { ConfigValidationError } from './types.ts';

/** Explicit step counts must be discrete; non-positive integers remain no-ops. */
export function assertIntegerSubstepCount(count: number): void {
  if (!Number.isSafeInteger(count)) {
    throw new ConfigValidationError(`Substep count must be a safe integer (got ${count}).`);
  }
}
