"""Select a fixed validation threshold; a failed constraint is never called ready."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from common import FALLBACK, INTENTS, read_jsonl, write_json, file_sha, policy_metrics, normalize

from focus_scope import focus_scope_overrides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--model', default='artifacts/intent_pipeline.joblib')
    ap.add_argument('--reports', default='reports')
    ap.add_argument('--artifacts', default='artifacts')
    ap.add_argument('--ood-probe', default=None)
    ap.add_argument('--dataset-version', required=True)
    ap.add_argument('--t-min', type=float, default=0.20)
    ap.add_argument('--t-max', type=float, default=0.90)
    ap.add_argument('--min-acc-accepted', type=float, default=0.95)
    ap.add_argument('--max-false-accept-oos', type=float, default=0.10)
    ap.add_argument('--max-false-reject', type=float, default=0.15)
    ap.add_argument('--block-focus-extension', action='store_true')
    a = ap.parse_args()
    if not 0 <= a.t_min <= a.t_max <= 1:
        raise SystemExit('Require 0 <= t-min <= t-max <= 1')
    constraints = [a.min_acc_accepted, a.max_false_accept_oos, a.max_false_reject]
    if any(not 0 <= v <= 1 for v in constraints):
        raise SystemExit('Constraints must be in [0,1]')
    model_path = Path(a.model)
    if model_path.resolve().parent != Path(a.artifacts).resolve():
        raise SystemExit('--model must be inside --artifacts for a portable bundle')
    meta_path = Path(a.artifacts) / 'run_meta.json'
    if not meta_path.exists():
        raise SystemExit('Missing run_meta.json; run train.py first')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if meta['model_sha256'] != file_sha(model_path) or meta['train_sha256'] != file_sha(Path(a.data) / 'train.jsonl') or meta['validation_sha256'] != file_sha(Path(a.data) / 'validation.jsonl'):
        raise SystemExit('Model/train/validation changed since training; train again')
    model = joblib.load(model_path)
    if set(model.classes_) != set(INTENTS):
        raise SystemExit('Model must contain all 7 labels')
    va = read_jsonl(Path(a.data) / 'validation.jsonl')
    tr = read_jsonl(Path(a.data) / 'train.jsonl')
    if set(r['intent'] for r in va) != set(INTENTS):
        raise SystemExit('Validation must contain all 7 labels, including OOS')
    y = np.array([r['intent'] for r in va])
    pp = model.predict_proba([r['text'] for r in va])
    conf, pred = pp.max(axis=1), model.classes_[pp.argmax(axis=1)]
    if sum(y == FALLBACK) < 20:
        print('WARNING: validation has <20 OOS examples; report denominators and uncertainty.')
    probe = None
    if a.ood_probe:
        pr = read_jsonl(a.ood_probe)
        if not pr or any(r.get('intent') != FALLBACK for r in pr):
            raise SystemExit('Probe must be nonempty and every intent must be out_of_scope')
        known = {normalize(r['text']) for r in tr + va}
        known_groups = {r['paraphrase_group_id'] for r in tr + va}
        if any(normalize(r['text']) in known or r.get('paraphrase_group_id') in known_groups for r in pr):
            raise SystemExit('Probe overlaps train/validation text or group')
        pp = model.predict_proba([r['text'] for r in pr])
        probe = (np.array([FALLBACK] * len(pr)), model.classes_[pp.argmax(axis=1)], pp.max(axis=1))
    blocked = focus_scope_overrides([r['text'] for r in va], a.block_focus_extension)
    records = []
    for t in np.arange(a.t_min, a.t_max + 1e-9, 0.05):
        t = round(float(t), 6)
        row = {'threshold': t, **policy_metrics(y, pred, conf, t, blocked)}
        if probe is not None:
            row['false_accept_probe_rate'] = policy_metrics(*probe, t, focus_scope_overrides([r['text'] for r in pr], a.block_focus_extension))['false_accept_oos_rate']
            row['n_probe'] = len(probe[0])
        records.append(row)
    df = pd.DataFrame(records)
    Path(a.reports).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.reports) / 'threshold_results.csv', index=False)
    ok = df[(df.accuracy_on_accepted >= a.min_acc_accepted) &
            (df.false_accept_oos_rate <= a.max_false_accept_oos) &
            (df.false_reject_rate <= a.max_false_reject)]
    met = len(ok) > 0
    if met:
        chosen = ok.sort_values(['false_reject_rate', 'threshold']).iloc[0]
    else:
        # Diagnostic candidate only, never deploy automatically.
        cost = 2 * df.false_accept_oos_rate.fillna(1) + df.false_reject_rate.fillna(1) + 2 * (1 - df.accuracy_on_accepted.fillna(0))
        chosen = df.loc[cost.idxmin()]
    cfg = {
        'model_file': model_path.name, 'model_sha256': file_sha(model_path),
        'labels': INTENTS, 'fallback_intent': FALLBACK, 'threshold': float(chosen.threshold),
        'constraints_met': bool(met), 'deployment_status': 'validation_passed' if met else 'needs_review',
        'selection_note': 'minimize false rejection among feasible thresholds' if met else 'diagnostic candidate only; no threshold meets constraints',
        'constraints': {'min_acc_accepted': a.min_acc_accepted, 'max_false_accept_oos': a.max_false_accept_oos, 'max_false_reject': a.max_false_reject},
        'selected_metrics': {k: (None if pd.isna(v) else float(v)) for k, v in chosen.items()},
        'policy': 'empty -> clarify; confidence < threshold -> clarify; OOS -> out_of_scope; otherwise accept for slot validation',
        'block_focus_extension': a.block_focus_extension,
        'dataset_version': a.dataset_version, 'validation_sha256': file_sha(Path(a.data) / 'validation.jsonl'),
        'train_sha256': file_sha(Path(a.data) / 'train.jsonl'),
        'sklearn_version': sklearn.__version__, 'probe_used_for_selection': False,
        'normalization': 'NFC, lowercase, punctuation to spaces; preserve Vietnamese accents, digits and negation; preserve raw text for slots',
    }
    write_json(Path(a.artifacts) / 'inference_config.json', cfg)
    print(df.round(3).to_string(index=False))
    print(cfg['deployment_status'], cfg['threshold'], cfg['selection_note'])


if __name__ == '__main__':
    main()
