export interface IntentModelMetadata {
  version: number;
  trainingCount: number;
  classes: string[];
  slots: string[][];
  terms: string[];
  featureCount: number;
}

export interface ExtractedIntent {
  category: string;
  args: Record<string, string>;
}

interface Surface {
  chars: string[];
  starts: number[];
  ends: number[];
}

// scikit-learn FeatureHasher uses abs(signed MurmurHash3) with seed zero.
function featureIndex(bytes: Uint8Array, count: number): number {
  let hash = 0;
  let offset = 0;
  while (offset + 4 <= bytes.length) {
    const word = bytes[offset] | (bytes[offset + 1] << 8) | (bytes[offset + 2] << 16) | (bytes[offset + 3] << 24);
    const mixed = Math.imul(word, 0xcc9e2d51);
    hash ^= Math.imul((mixed << 15) | (mixed >>> 17), 0x1b873593);
    hash = (Math.imul((hash << 13) | (hash >>> 19), 5) + 0xe6546b64) | 0;
    offset += 4;
  }
  let tail = 0;
  for (let i = offset; i < bytes.length; ++i) tail |= bytes[i] << (8 * (i - offset));
  const mixed = Math.imul(tail, 0xcc9e2d51);
  hash ^= Math.imul((mixed << 15) | (mixed >>> 17), 0x1b873593);
  hash ^= bytes.length;
  hash = Math.imul(hash ^ (hash >>> 16), 0x85ebca6b);
  hash = Math.imul(hash ^ (hash >>> 13), 0xc2b2ae35);
  hash ^= hash >>> 16;
  return Math.abs(hash) % count;
}

function surface(raw: string): Surface {
  const result: Surface = { chars: [], starts: [], ends: [] };
  let offset = 0;
  for (const char of Array.from(raw)) {
    for (const normalized of Array.from(char.normalize('NFKC').toLowerCase())) {
      if (/\s/u.test(normalized)) continue;
      result.chars.push(normalized);
      result.starts.push(offset);
      result.ends.push(offset + char.length);
    }
    offset += char.length;
  }
  return result;
}

function signature(char: string): string {
  if (/[\p{Nd}\u1369-\u1371\u19da]/u.test(char)) return 'D';
  if (/[a-z]/.test(char)) return 'A';
  if (/\p{P}/u.test(char)) return 'P';
  return char === '^' || char === '$' ? char : 'C';
}

export class ExtractiveIntentModel {
  private meta: IntentModelMetadata;
  private vocabulary: Map<string, number> = new Map<string, number>();
  private idf: Float32Array;
  private classBias: Float32Array;
  private classWeights: Float32Array;
  private boundaryBias: Float32Array;
  private boundaryWeights: Float32Array;
  private presenceBias: number;
  private presenceWeights: Float32Array;
  private encode: (value: string) => Uint8Array;

  constructor(meta: IntentModelMetadata, weights: Float32Array, encode: (value: string) => Uint8Array) {
    const terms = meta.terms.length;
    const classes = meta.classes.length;
    const boundaryOffset = terms + classes + terms * classes;
    const presenceOffset = boundaryOffset + 5 + 5 * meta.featureCount;
    if (meta.version !== 1 || !terms || !classes || meta.slots.length !== classes ||
      meta.featureCount !== 262144 || weights.length !== presenceOffset + 1 + meta.featureCount) {
      throw new Error('Invalid extractive intent model');
    }
    this.meta = meta;
    this.encode = encode;
    for (let i = 0; i < terms; ++i) this.vocabulary.set(meta.terms[i], i);
    this.idf = weights.subarray(0, terms);
    this.classBias = weights.subarray(terms, terms + classes);
    this.classWeights = weights.subarray(terms + classes, boundaryOffset);
    this.boundaryBias = weights.subarray(boundaryOffset, boundaryOffset + 5);
    this.boundaryWeights = weights.subarray(boundaryOffset + 5, presenceOffset);
    this.presenceBias = weights[presenceOffset];
    this.presenceWeights = weights.subarray(presenceOffset + 1);
  }

  predict(raw: string): ExtractedIntent {
    const selected = this.classify(raw);
    const category = this.meta.classes[selected];
    const result: ExtractedIntent = { category, args: {} };
    const input = surface(raw);
    if (!input.chars.length) return result;
    for (const slot of this.meta.slots[selected]) {
      const span = this.extract(input, category, slot);
      if (span.length) result.args[slot] = raw.slice(span[0], span[1]);
    }
    return result;
  }

  private classify(raw: string): number {
    // The classifier uses the original text; per-character NFKC applies only to slots.
    const chars = Array.from(raw.toLowerCase().replace(/\s\s+/gu, ' '));
    const counts = new Map<number, number>();
    for (let width = 1; width <= 3; ++width) {
      for (let i = 0; i + width <= chars.length; ++i) {
        const term = this.vocabulary.get(chars.slice(i, i + width).join(''));
        if (term !== undefined) counts.set(term, (counts.get(term) ?? 0) + 1);
      }
    }
    const values = new Map<number, number>();
    let squaredNorm = 0;
    counts.forEach((count: number, term: number): void => {
      const value = (1 + Math.log(count)) * this.idf[term];
      values.set(term, value);
      squaredNorm += value * value;
    });
    const norm = Math.sqrt(squaredNorm);
    const scores = new Float64Array(this.classBias);
    const classes = scores.length;
    values.forEach((value: number, term: number): void => {
      const weight = value / norm;
      for (let i = 0; i < classes; ++i) scores[i] += this.classWeights[term * classes + i] * weight;
    });
    let best = 0;
    for (let i = 1; i < classes; ++i) {
      if (scores[i] > scores[best]) best = i;
    }
    return best;
  }

  private index(feature: string): number {
    return featureIndex(this.encode(feature), this.meta.featureCount);
  }

  private presence(chars: string[], category: string, slot: string): number {
    const qualified = category + '|' + slot;
    let score = this.presenceBias + this.presenceWeights[this.index('slot=' + slot)] +
      this.presenceWeights[this.index('category=' + qualified)];
    for (let width = 1; width <= 3; ++width) {
      const grams = new Set<string>();
      for (let i = 0; i + width <= chars.length; ++i) grams.add(chars.slice(i, i + width).join(''));
      grams.forEach((gram: string): void => {
        score += this.presenceWeights[this.index(gram)] + this.presenceWeights[this.index(slot + '|' + gram)];
        if (width < 3) score += this.presenceWeights[this.index(qualified + '|' + gram)];
      });
    }
    return score;
  }

  private boundary(padded: string[], position: number, length: number, category: string, slot: string): Float64Array {
    const at = position + 3;
    const keys: string[] = [];
    for (let j = -3; j <= 3; ++j) keys.push('C' + j.toString() + '=' + padded[at + j]);
    for (let n = 2; n <= 3; ++n) {
      keys.push('L' + n.toString() + '=' + padded.slice(at - n, at).join(''));
      keys.push('R' + n.toString() + '=' + padded.slice(at + 1, at + 1 + n).join(''));
    }
    keys.push('B=' + padded.slice(at - 1, at + 1).join(''));
    keys.push('F=' + padded.slice(at, at + 2).join(''));
    keys.push('T=' + padded.slice(at - 1, at + 2).map(signature).join(''));
    keys.push('P=' + Math.min(4, position).toString());
    keys.push('E=' + Math.min(4, length - position - 1).toString());

    const scores = new Float64Array(this.boundaryBias);
    const qualified = category + '|' + slot;
    for (const key of keys) {
      this.addBoundary(scores, key);
      this.addBoundary(scores, slot + '|' + key);
      this.addBoundary(scores, qualified + '|' + key);
    }
    this.addBoundary(scores, 'slot=' + slot);
    this.addBoundary(scores, 'category=' + qualified);
    const outside = scores[3];
    for (let i = 0; i < scores.length; ++i) scores[i] -= outside;
    return scores;
  }

  private addBoundary(scores: Float64Array, key: string): void {
    const offset = this.index(key) * scores.length;
    for (let i = 0; i < scores.length; ++i) scores[i] += this.boundaryWeights[offset + i];
  }

  private extract(input: Surface, category: string, slot: string): number[] {
    const length = input.chars.length;
    const padded = ['^', '^', '^'].concat(input.chars, ['$', '$', '$']);
    const scores: Float64Array[] = [];
    const prefix = new Float64Array(length + 1);
    let best = -Infinity;
    let start = 0;
    let end = 0;
    // Boundary weights are in B, E, I, O, S order. Subtracting O scores
    // compares each proposed span with leaving all its characters outside.
    for (let i = 0; i < length; ++i) {
      const row = this.boundary(padded, i, length, category, slot);
      scores.push(row);
      prefix[i + 1] = prefix[i] + row[2];
      if (row[4] > best) {
        best = row[4];
        start = i;
        end = i;
      }
    }
    for (let distance = 1; distance < Math.min(length, 40); ++distance) {
      const scale = Math.sqrt(distance + 1);
      for (let i = 0; i + distance < length; ++i) {
        const j = i + distance;
        const score = (scores[i][0] + scores[j][1] + prefix[j] - prefix[i + 1]) / scale;
        if (score > best) {
          best = score;
          start = i;
          end = j;
        }
      }
    }
    // The presence prior and cutoff were selected on the separate development set.
    return best + 0.5 * this.presence(input.chars, category, slot) > -2 ?
      [input.starts[start], input.ends[end]] : [];
  }
}
