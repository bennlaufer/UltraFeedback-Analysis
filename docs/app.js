import { loadScorer, scorePrompt } from './js/scorer.js';
import { isBlankPrompt } from './js/features.js';

const EXAMPLE = 'Explain photosynthesis to a 10-year-old.';
const MEGABYTE = 1_000_000;

const form = document.getElementById('score-form');
const promptInput = document.getElementById('prompt');
const promptCount = document.getElementById('prompt-count');
const promptError = document.getElementById('prompt-error');
const scoreButton = document.getElementById('score-button');
const exampleButton = document.getElementById('example-button');
const clearButton = document.getElementById('clear-button');
const sortSelect = document.getElementById('sort');
const statusLine = document.getElementById('status');
const progress = document.getElementById('progress');
const errorBox = document.getElementById('error');
const emptyNote = document.getElementById('empty');
const resultsArea = document.getElementById('results-area');
const resultsBody = document.getElementById('results');
const staleNote = document.getElementById('stale-note');
const timing = document.getElementById('timing');
const resultsPanel = resultsArea.closest('section');

let scorerPromise = null;
let scored = null;

promptInput.value = EXAMPLE;
updateCount();

function updateCount() {
  const count = Array.from(promptInput.value).length;
  promptCount.textContent = `${count} ${count === 1 ? 'character' : 'characters'}`;
}

function megabytes(bytes) {
  return (bytes / MEGABYTE).toFixed(1);
}

function showProgress({ stage, loaded, total }) {
  statusLine.textContent = total
    ? `${stage}: ${megabytes(loaded)} of ${megabytes(total)} MB`
    : `${stage}…`;
  progress.hidden = false;
  if (total) {
    progress.max = total;
    progress.value = loaded;
  } else {
    progress.removeAttribute('value');
  }
}

function ensureScorer() {
  if (!scorerPromise) {
    scorerPromise = loadScorer(showProgress).catch((error) => {
      scorerPromise = null;
      throw error;
    });
  }
  return scorerPromise;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function clearErrors() {
  errorBox.hidden = true;
  errorBox.textContent = '';
  promptError.hidden = true;
  promptError.textContent = '';
}

function setBusy(busy) {
  scoreButton.disabled = busy;
  resultsPanel.setAttribute('aria-busy', String(busy));
}

function compareNames(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function renderResults() {
  const rows = [...scored.result.predictions];
  if (sortSelect.value === 'name') rows.sort((a, b) => compareNames(a.name, b.name));
  else rows.sort((a, b) => b.raw - a.raw || compareNames(a.name, b.name));

  resultsBody.replaceChildren(...rows.map(({ name, raw }) => {
    const row = document.createElement('tr');
    const label = document.createElement('th');
    label.scope = 'row';
    label.textContent = name;
    const value = document.createElement('td');
    value.textContent = raw.toFixed(2);
    row.append(label, value);
    return row;
  }));
  resultsArea.hidden = false;
  emptyNote.hidden = true;
  timing.textContent = `Scored on this device in ${Math.round(scored.result.scoredMs)} ms.`;
  staleNote.hidden = promptInput.value === scored.text;
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  clearErrors();
  const text = promptInput.value;
  if (isBlankPrompt(text)) {
    promptError.textContent = 'Enter a prompt with some text before scoring.';
    promptError.hidden = false;
    promptInput.focus();
    return;
  }
  setBusy(true);
  try {
    const scorer = await ensureScorer();
    statusLine.textContent = 'Scoring your prompt…';
    progress.hidden = true;
    const result = await scorePrompt(scorer, text, scorer.predictor.model_names);
    scored = { text, result };
    statusLine.textContent = '';
    renderResults();
  } catch (error) {
    statusLine.textContent = '';
    progress.hidden = true;
    const reason = String(error.message || error).replace(/\.$/, '');
    showError(`Scoring failed: ${reason}. Check your connection and select Score prompt to try again.`);
  } finally {
    setBusy(false);
  }
});

promptInput.addEventListener('input', () => {
  updateCount();
  if (scored) staleNote.hidden = promptInput.value === scored.text;
});

exampleButton.addEventListener('click', () => {
  promptInput.value = EXAMPLE;
  updateCount();
  clearErrors();
  if (scored) staleNote.hidden = promptInput.value === scored.text;
  promptInput.focus();
});

clearButton.addEventListener('click', () => {
  promptInput.value = '';
  updateCount();
  clearErrors();
  scored = null;
  resultsBody.replaceChildren();
  resultsArea.hidden = true;
  staleNote.hidden = true;
  timing.textContent = '';
  emptyNote.hidden = false;
  statusLine.textContent = '';
  promptInput.focus();
});

sortSelect.addEventListener('change', () => {
  if (scored) renderResults();
});
