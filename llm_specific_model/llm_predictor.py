"""Features and saved-bundle access for the llm_specific_model predictor.

The training notebook and the check notebook both import this file, so the
feature order and preprocessing are defined in one place. Load only bundles
that this project created: they are stored with joblib, which runs code when
it loads a file.
"""

from __future__ import annotations

import json
import platform
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ENCODER_NAME = 'all-MiniLM-L6-v2'
COUNT_COLUMNS = ['n_chars', 'n_words', 'n_question_marks', 'n_digits', 'n_code_blocks']
TFIDF_MAX_FEATURES = 500
EMBEDDING_DIM = 384
MODEL_COLUMN = len(COUNT_COLUMNS)
PROMPT_WIDTH = len(COUNT_COLUMNS) + TFIDF_MAX_FEATURES + EMBEDDING_DIM
FEATURE_WIDTH = PROMPT_WIDTH + 1


def prompt_counts(text: pd.Series) -> np.ndarray:
    features = pd.DataFrame({
        'n_chars': text.str.len(),
        'n_words': text.str.split().str.len(),
        'n_question_marks': text.str.count(r'\?'),
        'n_digits': text.str.count(r'\d'),
        'n_code_blocks': text.str.count('```') // 2,
    }, index=text.index)
    return features.to_numpy(dtype=float)


def prompt_block(texts: list[str], vectorizer, encoder) -> np.ndarray:
    """Rows of [five counts | TF-IDF words | meaning embedding], one per prompt."""
    text = pd.Series(list(texts), dtype=object)
    words = vectorizer.transform(text).toarray()
    meaning = encoder.encode(text.tolist(), batch_size=64, show_progress_bar=False)
    return np.hstack([prompt_counts(text), words, meaning])


def assemble(block: np.ndarray, row_index: np.ndarray, model_codes: np.ndarray) -> np.ndarray:
    """Feature rows in feature_names order: prompt counts, model code, words, meaning."""
    features = np.empty((len(model_codes), FEATURE_WIDTH))
    features[:, :MODEL_COLUMN] = block[row_index, :MODEL_COLUMN]
    features[:, MODEL_COLUMN] = model_codes
    features[:, MODEL_COLUMN + 1:] = block[row_index, MODEL_COLUMN:]
    return features


def feature_names(vectorizer) -> list[str]:
    words = [f'word: {term}' for term in vectorizer.get_feature_names_out()]
    meaning = [f'meaning {i}' for i in range(EMBEDDING_DIM)]
    return [*COUNT_COLUMNS, 'answering_model', *words, *meaning]


def library_versions() -> dict[str, str]:
    packages = ['numpy', 'pandas', 'scikit-learn', 'joblib', 'sentence-transformers']
    versions = {'python': platform.python_version()}
    versions.update({name: version(name) for name in packages})
    return versions


@dataclass
class Bundle:
    predictor: object
    vectorizer: object
    encoder: object
    metadata: dict

    @property
    def model_names(self) -> list[str]:
        return self.metadata['model_names']


def save_bundle(bundle_dir: Path, bundle: Bundle) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle.predictor, bundle_dir / 'predictor.joblib')
    joblib.dump(bundle.vectorizer, bundle_dir / 'text_vectorizer.joblib')
    bundle.encoder.save(str(bundle_dir / 'sentence_encoder'))
    (bundle_dir / 'metadata.json').write_text(json.dumps(bundle.metadata, indent=2) + '\n')


def load_bundle(bundle_dir: Path) -> Bundle:
    metadata_path = bundle_dir / 'metadata.json'
    if not metadata_path.exists():
        raise FileNotFoundError(
            f'No saved predictor at {bundle_dir}. Run "1. train predictor.ipynb" first.')
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            'sentence-transformers is needed to load the predictor. '
            'Install it with python3 -m pip install sentence-transformers') from exc

    metadata = json.loads(metadata_path.read_text())
    saved = metadata['library_versions']
    current = library_versions()
    changed = {name: (saved.get(name), now) for name, now in current.items() if saved.get(name) != now}
    if changed:
        warnings.warn(f'Library versions differ from training (saved, now): {changed}')

    return Bundle(
        predictor=joblib.load(bundle_dir / 'predictor.joblib'),
        vectorizer=joblib.load(bundle_dir / 'text_vectorizer.joblib'),
        encoder=SentenceTransformer(str(bundle_dir / 'sentence_encoder')),
        metadata=metadata,
    )


def model_codes(bundle: Bundle, model_names: list[str]) -> np.ndarray:
    known = {name: code for code, name in enumerate(bundle.model_names)}
    unknown = [name for name in model_names if name not in known]
    if unknown:
        raise ValueError(
            f'Unknown answering model(s) {unknown}. The predictor only knows: {bundle.model_names}')
    return np.array([known[name] for name in model_names])


def predict(bundle: Bundle, prompt: str, model_names: list[str]) -> np.ndarray:
    """Raw predicted GPT-4 overall rating for one prompt, once per answering model name."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('The prompt is blank. Enter some text to score.')
    codes = model_codes(bundle, model_names)
    block = prompt_block([prompt], bundle.vectorizer, bundle.encoder)
    features = assemble(block, np.zeros(len(codes), dtype=int), codes)
    return bundle.predictor.predict(features)
