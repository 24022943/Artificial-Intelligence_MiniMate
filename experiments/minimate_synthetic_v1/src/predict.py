"""Backend interface. No slot extraction or task execution takes place here."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import joblib
from common import FALLBACK, normalize, route_decision, file_sha
from focus_scope import focus_scope_override
ART = Path(__file__).resolve().parent.parent / 'artifacts'


class IntentPredictor:
    def __init__(self, artifacts_dir=ART, allow_unapproved=False):
        artifacts_dir = Path(artifacts_dir)
        self.cfg = json.loads((artifacts_dir / 'inference_config.json').read_text(encoding='utf-8'))
        if not self.cfg.get('constraints_met') and not allow_unapproved:
            raise ValueError('Threshold needs review; allow_unapproved=True is for diagnostics only')
        self.threshold = self.cfg['threshold']
        model_path = artifacts_dir / self.cfg['model_file']
        if file_sha(model_path) != self.cfg['model_sha256']:
            raise ValueError('Model/config mismatch. Select threshold again for this model.')
        self.model = joblib.load(model_path)
        if set(self.model.classes_) != set(self.cfg['labels']):
            raise ValueError('Model/config labels mismatch')

    def predict(self, text):
        if not isinstance(text, str) or not normalize(text):
            return {'predicted_intent': None, 'confidence': None, 'decision': 'clarify', 'reason': 'empty_input'}
        if self.cfg.get('block_focus_extension'):
            override = focus_scope_override(text)
            if override == 'out_of_scope':
                return {'predicted_intent': FALLBACK, 'confidence': None,
                        'decision': override, 'reason': 'unsupported_focus_extension'}
            if override == 'clarify':
                return {'predicted_intent': None, 'confidence': None,
                        'decision': override, 'reason': 'ambiguous_focus_extension_question'}
        p = self.model.predict_proba([text])[0]
        i = int(p.argmax())
        intent, confidence = str(self.model.classes_[i]), float(p[i])
        return {'predicted_intent': intent, 'confidence': round(confidence, 6),
                'decision': route_decision(intent, confidence, self.threshold)}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('text', nargs='+')
    ap.add_argument('--artifacts', default=str(ART))
    ap.add_argument('--allow-unapproved', action='store_true')
    a = ap.parse_args()
    predictor = IntentPredictor(a.artifacts, allow_unapproved=a.allow_unapproved)
    for text in a.text:
        print(json.dumps(predictor.predict(text), ensure_ascii=False))
