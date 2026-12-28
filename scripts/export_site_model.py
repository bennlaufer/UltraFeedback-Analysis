#!/usr/bin/env python3
"""Export the saved llm_specific_model bundle to plain JSON and files for the static site.

Reads data/llm_specific_model/ (made by "1. train predictor.ipynb") and writes
docs/model/. Nothing is pickled in the output: the TF-IDF vocabulary, the
histogram-boosting trees and the model-name map are JSON, and the encoder is
the ONNX file plus its WordPiece vocabulary. The export checks its own
trees against the fitted scikit-learn predictor before writing anything.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'data' / 'llm_specific_model'
ENCODER = ROOT / 'data' / 'encoder'
OUT = ROOT / 'docs' / 'model'

COUNT_COLUMNS = 5
MODEL_COLUMN = 5
TFIDF_WIDTH = 500
EMBEDDING_WIDTH = 384
FEATURE_WIDTH = MODEL_COLUMN + 1 + TFIDF_WIDTH + EMBEDDING_WIDTH
ENCODER_FILES = ('onnx/model.onnx', 'vocab.txt', 'config.json', 'README.md')
ENCODER_REVISION = '751bff37182d3f1213fa05d7196b954e230abad9'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def export_tfidf(vectorizer) -> dict:
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.lowercase is True
    assert vectorizer.strip_accents is None
    assert vectorizer.token_pattern == r'(?u)\b\w\w+\b'
    assert vectorizer.sublinear_tf is True
    assert vectorizer.norm == 'l2' and vectorizer.use_idf is True
    assert vectorizer.binary is False and vectorizer.stop_words is None
    terms = [str(term) for term in vectorizer.get_feature_names_out()]
    assert len(terms) == TFIDF_WIDTH
    assert [vectorizer.vocabulary_[term] for term in terms] == list(range(TFIDF_WIDTH))
    return {
        'ngram_range': [1, 2],
        'terms': terms,
        'idf': [float(value) for value in vectorizer.idf_],
    }


def categorical_mapping(predictor) -> tuple[np.ndarray, np.ndarray]:
    """Map the predictor's internal feature order back to the 890-column order.

    scikit-learn moves categorical columns first, then keeps the numeric columns
    in their original order, and encodes categories as their sorted position.
    """
    is_categorical = np.asarray(predictor.is_categorical_, dtype=bool)
    assert is_categorical.sum() == 1 and is_categorical[MODEL_COLUMN]
    internal_to_original = np.concatenate([
        np.flatnonzero(is_categorical),
        np.flatnonzero(~is_categorical),
    ])
    encoder = predictor._preprocessor.named_transformers_['encoder']
    categories = np.asarray(encoder.categories_[0], dtype=float)
    assert np.array_equal(categories, np.arange(len(categories), dtype=float))
    return internal_to_original, categories


def export_trees(predictor, internal_to_original: np.ndarray, categories: np.ndarray) -> dict:
    known = [int(value) for value in categories]
    trees = []
    for iteration in predictor._predictors:
        assert len(iteration) == 1
        tree = iteration[0]
        nodes = tree.nodes
        bitsets = tree.raw_left_cat_bitsets
        exported = {
            'value': [], 'feature': [], 'threshold': [], 'left': [], 'right': [],
            'missing_left': [], 'categories_left': [],
        }
        for node in nodes:
            exported['value'].append(float(node['value']))
            if node['is_leaf']:
                exported['feature'].append(-1)
                exported['threshold'].append(0.0)
                exported['left'].append(-1)
                exported['right'].append(-1)
                exported['missing_left'].append(0)
                exported['categories_left'].append(None)
                continue
            feature = int(node['feature_idx'])
            exported['feature'].append(int(internal_to_original[feature]))
            exported['left'].append(int(node['left']))
            exported['right'].append(int(node['right']))
            exported['missing_left'].append(int(node['missing_go_to_left']))
            if node['is_categorical']:
                words = bitsets[int(node['bitset_idx'])]
                left = [value for value in range(256)
                        if (int(words[value // 32]) >> (value % 32)) & 1]
                exported['threshold'].append(0.0)
                exported['categories_left'].append(left)
            else:
                exported['threshold'].append(float(node['num_threshold']))
                exported['categories_left'].append(None)
        trees.append(exported)
    return {
        'baseline': float(np.asarray(predictor._baseline_prediction).ravel()[0]),
        'learning_rate': float(predictor.learning_rate),
        'known_categories': known,
        'trees': trees,
    }


def predict_from_export(exported: dict, features: np.ndarray) -> np.ndarray:
    """Traverse the exported trees the way the browser does, to check the export."""
    out = np.empty(len(features))
    for row, x in enumerate(features):
        total = exported['baseline']
        for tree in exported['trees']:
            index = 0
            while tree['feature'][index] >= 0:
                f = tree['feature'][index]
                value = x[f]
                if np.isnan(value):
                    go_left = bool(tree['missing_left'][index])
                elif tree['categories_left'][index] is not None:
                    code = int(value)
                    if code in tree['categories_left'][index]:
                        go_left = True
                    elif code in exported['known_categories']:
                        go_left = False
                    else:
                        go_left = bool(tree['missing_left'][index])
                else:
                    go_left = value <= tree['threshold'][index]
                index = tree['left'][index] if go_left else tree['right'][index]
            total += tree['value'][index]
        out[row] = total
    return out


def assemble_features(bundle_block: np.ndarray, codes: np.ndarray) -> np.ndarray:
    features = np.empty((len(codes), FEATURE_WIDTH))
    features[:, :MODEL_COLUMN] = bundle_block[:, :MODEL_COLUMN]
    features[:, MODEL_COLUMN] = codes
    features[:, MODEL_COLUMN + 1:] = bundle_block[:, MODEL_COLUMN:]
    return features


def main() -> None:
    sys.path.insert(0, str(ROOT / 'llm_specific_model'))
    predictor = joblib.load(BUNDLE / 'predictor.joblib')
    vectorizer = joblib.load(BUNDLE / 'text_vectorizer.joblib')
    metadata = json.loads((BUNDLE / 'metadata.json').read_text())
    model_names = metadata['model_names']
    assert len(model_names) == 17 and model_names == sorted(model_names)
    assert predictor.n_features_in_ == FEATURE_WIDTH

    internal_to_original, categories = categorical_mapping(predictor)
    tfidf = export_tfidf(vectorizer)
    trees = export_trees(predictor, internal_to_original, categories)

    rng = np.random.default_rng(0)
    sample = rng.normal(size=(200, FEATURE_WIDTH))
    sample[:, :COUNT_COLUMNS] = np.abs(sample[:, :COUNT_COLUMNS]) * 50
    sample[:, MODEL_COLUMN] = rng.integers(0, len(model_names), size=200)
    expected = predictor.predict(sample)
    got = predict_from_export(trees, sample)
    worst = float(np.abs(expected - got).max())
    if worst != 0.0:
        raise SystemExit(f'exported trees disagree with the fitted predictor: {worst}')

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / 'encoder' / 'onnx').mkdir(parents=True)
    for name in ENCODER_FILES:
        shutil.copyfile(ENCODER / name, OUT / 'encoder' / name)

    (OUT / 'tfidf.json').write_text(json.dumps(tfidf, ensure_ascii=False, separators=(',', ':')) + '\n')
    (OUT / 'predictor.json').write_text(json.dumps({
        'model_names': model_names,
        'feature_width': FEATURE_WIDTH,
        'model_column': MODEL_COLUMN,
        **trees,
    }, separators=(',', ':')) + '\n')

    files = {}
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and path.name != 'manifest.json':
            files[str(path.relative_to(OUT))] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    manifest = {
        'predictor_bundle': str(BUNDLE.relative_to(ROOT)),
        'training_rows': metadata['n_training_rows'],
        'encoder': {'name': metadata['encoder'], 'revision': ENCODER_REVISION,
                    'precision': 'float32 (onnx/model.onnx)'},
        'library_versions': metadata['library_versions'],
        'export_versions': {'numpy': version('numpy'), 'scikit-learn': version('scikit-learn')},
        'check': {'exported_tree_gap_on_random_rows': worst, 'rows': len(sample)},
        'files': files,
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    total = sum(item['bytes'] for item in files.values())
    print(f'wrote {len(files)} files, {total:,} bytes, to {OUT}')
    print(f'exported trees match the fitted predictor on {len(sample)} random rows: gap {worst}')


if __name__ == '__main__':
    main()
