const PY_SPACE_CODES = new Set([
  0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0,
  0x1680, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

const CJK_RANGES = [
  [0x4e00, 0x9fff], [0x3400, 0x4dbf], [0x20000, 0x2a6df], [0x2a700, 0x2b73f],
  [0x2b740, 0x2b81f], [0x2b820, 0x2ceaf], [0xf900, 0xfaff], [0x2f800, 0x2fa1f],
];

const ASCII_PUNCT = /[!-/:-@[-`{-~]/;
const WORD_CHAR = /[\p{L}\p{N}_]/u;
const DIGIT_CHAR = /\p{Nd}/u;
const DROPPED_CHAR = /[\p{Cc}\p{Cf}\p{Co}\p{Mn}]/u;
const TAB_NEWLINE_RETURN = new Set([0x09, 0x0a, 0x0d]);
const WHITESPACE = /\p{White_Space}/u;
const UNK_ID = 100;
const CLS_ID = 101;
const SEP_ID = 102;
const MAX_CONTENT_TOKENS = 254;
const MAX_CHARS_PER_WORD = 100;

export function createUnicodeRules(ranges) {
  const starts = ranges.map((range) => range[0]);
  function override(code) {
    let low = 0;
    let high = starts.length - 1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      if (starts[middle] > code) high = middle - 1;
      else if (ranges[middle][1] < code) low = middle + 1;
      else return ranges[middle];
    }
    return null;
  }
  return {
    isWord(char) {
      const range = override(char.codePointAt(0));
      return range ? range[2] === 1 : WORD_CHAR.test(char);
    },
    isDigit(char) {
      const range = override(char.codePointAt(0));
      return range ? range[3] === 1 : DIGIT_CHAR.test(char);
    },
    isDropped(char) {
      const range = override(char.codePointAt(0));
      if (range) return range[4] === 1;
      return DROPPED_CHAR.test(char) && !TAB_NEWLINE_RETURN.has(char.codePointAt(0));
    },
    isUnassigned(char) {
      const range = override(char.codePointAt(0));
      return range !== null && range[5] === 1;
    },
  };
}

export function lowerChar(char, rules) {
  return rules.isUnassigned(char) ? char : char.toLowerCase();
}

export function isPySpace(char) {
  const code = char.codePointAt(0);
  return PY_SPACE_CODES.has(code) || (code >= 0x2000 && code <= 0x200a);
}

export function isBlankPrompt(text) {
  return Array.from(text).every(isPySpace);
}

export function promptCounts(text, rules) {
  const nChars = Array.from(text).length;
  let nWords = 0;
  let inWord = false;
  for (const char of text) {
    if (isPySpace(char)) {
      inWord = false;
    } else if (!inWord) {
      nWords += 1;
      inWord = true;
    }
  }
  const nQuestionMarks = text.split('?').length - 1;
  let nDigits = 0;
  for (const char of text) {
    if (rules.isDigit(char)) nDigits += 1;
  }
  const nCodeBlocks = Math.floor((text.split('```').length - 1) / 2);
  return [nChars, nWords, nQuestionMarks, nDigits, nCodeBlocks];
}

function isCjk(code) {
  return CJK_RANGES.some(([low, high]) => code >= low && code <= high);
}

function isBertPunctuation(char) {
  return ASCII_PUNCT.test(char) || /\p{P}/u.test(char);
}

function normalizeForBert(text, rules) {
  let normalized = '';
  for (const char of text) {
    const code = char.codePointAt(0);
    if (code === 0xfffd || rules.isDropped(char)) continue;
    if (WHITESPACE.test(char)) {
      normalized += ' ';
      continue;
    }
    if (rules.isUnassigned(char)) {
      normalized += char;
      continue;
    }
    const pad = isCjk(code);
    if (pad) normalized += ' ';
    for (const lowered of lowerChar(char, rules).normalize('NFD')) {
      if (!rules.isDropped(lowered)) normalized += lowered;
    }
    if (pad) normalized += ' ';
  }
  return normalized;
}

function splitBertWords(normalized) {
  const words = [];
  let current = '';
  for (const char of normalized) {
    if (WHITESPACE.test(char)) {
      if (current) words.push(current);
      current = '';
    } else if (isBertPunctuation(char)) {
      if (current) words.push(current);
      words.push(char);
      current = '';
    } else {
      current += char;
    }
  }
  if (current) words.push(current);
  return words;
}

function wordpieceIds(word, vocab) {
  const chars = Array.from(word);
  if (chars.length > MAX_CHARS_PER_WORD) return [UNK_ID];
  const ids = [];
  let start = 0;
  while (start < chars.length) {
    let end = chars.length;
    let id = null;
    while (start < end) {
      const piece = chars.slice(start, end).join('');
      const candidate = start > 0 ? `##${piece}` : piece;
      if (vocab.has(candidate)) {
        id = vocab.get(candidate);
        break;
      }
      end -= 1;
    }
    if (id === null) return [UNK_ID];
    ids.push(id);
    start = end;
  }
  return ids;
}

export function parseVocab(text) {
  const vocab = new Map();
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  lines.forEach((token, index) => vocab.set(token, index));
  return vocab;
}

export function encodeForMiniLM(text, vocab, rules) {
  const ids = [];
  for (const word of splitBertWords(normalizeForBert(text, rules))) {
    for (const id of wordpieceIds(word, vocab)) {
      if (ids.length === MAX_CONTENT_TOKENS) break;
      ids.push(id);
    }
    if (ids.length === MAX_CONTENT_TOKENS) break;
  }
  return [CLS_ID, ...ids, SEP_ID];
}

function wordNgrams(text, rules) {
  const tokens = [];
  let current = '';
  let length = 0;
  for (const char of text.toLowerCase()) {
    if (rules.isWord(char)) {
      current += char;
      length += 1;
    } else {
      if (length >= 2) tokens.push(current);
      current = '';
      length = 0;
    }
  }
  if (length >= 2) tokens.push(current);
  const grams = [...tokens];
  for (let i = 0; i + 1 < tokens.length; i += 1) grams.push(`${tokens[i]} ${tokens[i + 1]}`);
  return grams;
}

export function tfidfVector(text, tfidf, rules) {
  const index = new Map(tfidf.terms.map((term, position) => [term, position]));
  const counts = new Map();
  for (const gram of wordNgrams(text, rules)) {
    const position = index.get(gram);
    if (position !== undefined) counts.set(position, (counts.get(position) || 0) + 1);
  }
  const vector = new Float64Array(tfidf.terms.length);
  let squared = 0;
  for (const [position, count] of counts) {
    const value = (1 + Math.log(count)) * tfidf.idf[position];
    vector[position] = value;
    squared += value * value;
  }
  const norm = Math.sqrt(squared);
  if (norm > 0) {
    for (let position = 0; position < vector.length; position += 1) vector[position] /= norm;
  }
  return vector;
}

export function meanPoolNormalize(hidden, tokenCount, width) {
  const pooled = new Float64Array(width);
  for (let token = 0; token < tokenCount; token += 1) {
    for (let dim = 0; dim < width; dim += 1) pooled[dim] += hidden[token * width + dim];
  }
  let squared = 0;
  for (let dim = 0; dim < width; dim += 1) {
    pooled[dim] /= tokenCount;
    squared += pooled[dim] * pooled[dim];
  }
  const norm = Math.sqrt(squared);
  for (let dim = 0; dim < width; dim += 1) pooled[dim] = Math.fround(pooled[dim] / norm);
  return pooled;
}
