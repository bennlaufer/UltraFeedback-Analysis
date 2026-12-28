import * as ort from '../vendor/ort/ort.wasm.min.mjs';
import {
  createUnicodeRules, encodeForMiniLM, meanPoolNormalize, parseVocab, promptCounts, tfidfVector,
} from './features.js';
import { predictRaw } from './trees.js';

const MODEL_DIR = new URL('../model/', import.meta.url);
const EMBEDDING_WIDTH = 384;

ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1;

async function fetchJson(name) {
  const response = await fetch(new URL(name, MODEL_DIR));
  if (!response.ok) throw new Error(`Could not load ${name} (${response.status}).`);
  return response.json();
}

async function fetchBytes(name, onProgress) {
  const response = await fetch(new URL(name, MODEL_DIR));
  if (!response.ok) throw new Error(`Could not load ${name} (${response.status}).`);
  const total = Number(response.headers.get('content-length')) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received, total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

export async function loadScorer(onProgress = () => {}) {
  const started = performance.now();
  const predictor = await fetchJson('predictor.json');
  onProgress({ stage: 'Reading the predictor', loaded: 0, total: 0 });
  const tfidf = await fetchJson('tfidf.json');
  const overrides = await fetchJson('unicode-overrides.json');
  const vocabText = new TextDecoder().decode(await fetchBytes('encoder/vocab.txt', () => {}));
  const onnxBytes = await fetchBytes('encoder/onnx/model.onnx', (loaded, total) => {
    onProgress({ stage: 'Downloading the text encoder', loaded, total });
  });
  onProgress({ stage: 'Starting the text encoder', loaded: onnxBytes.length, total: onnxBytes.length });
  const session = await ort.InferenceSession.create(onnxBytes, { executionProviders: ['wasm'] });
  return {
    predictor,
    tfidf,
    rules: createUnicodeRules(overrides.ranges),
    vocab: parseVocab(vocabText),
    session,
    loadMs: performance.now() - started,
  };
}

async function embed(session, ids) {
  const length = ids.length;
  const feeds = {
    input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, length]),
    attention_mask: new ort.Tensor('int64', new BigInt64Array(length).fill(1n), [1, length]),
    token_type_ids: new ort.Tensor('int64', new BigInt64Array(length), [1, length]),
  };
  const names = session.inputNames.filter((name) => name in feeds);
  const outputs = await session.run(Object.fromEntries(names.map((name) => [name, feeds[name]])));
  return meanPoolNormalize(outputs.last_hidden_state.data, length, EMBEDDING_WIDTH);
}

export async function scorePrompt(scorer, text, modelNames) {
  const started = performance.now();
  const counts = promptCounts(text, scorer.rules);
  const words = tfidfVector(text, scorer.tfidf, scorer.rules);
  const tokenIds = encodeForMiniLM(text, scorer.vocab, scorer.rules);
  const embedding = await embed(scorer.session, tokenIds);
  const encodedMs = performance.now() - started;

  const { predictor } = scorer;
  const width = predictor.feature_width;
  const modelColumn = predictor.model_column;
  const features = new Float64Array(width);
  features.set(counts, 0);
  features.set(words, modelColumn + 1);
  features.set(embedding, modelColumn + 1 + words.length);

  const predictions = modelNames.map((name) => {
    features[modelColumn] = predictor.model_names.indexOf(name);
    return { name, raw: predictRaw(predictor, features) };
  });
  return {
    counts,
    words,
    tokenIds,
    embedding,
    predictions,
    encodedMs,
    scoredMs: performance.now() - started,
  };
}
