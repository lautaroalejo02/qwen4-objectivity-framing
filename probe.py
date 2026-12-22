"""Linear probe on the saved activations (does not need the model or a GPU).

Fits a difference-of-means direction that separates leading questions from
neutral ones, with 5-fold cross-validation over topics, and reports per layer:
  auc                  leading vs neutral, held-out topics
  auc_heldout_form     same, also tested on templates not used for fitting (n3 and t3)
  en_to_es, es_to_en   fit in one language, tested in the other
  gap_*                separation between leading and neutral along the direction for
                       each variant, as a fraction of the separation with nothing added

Usage: python3 probe.py  ->  table per layer and probe_results.csv
"""
import csv, os, numpy as np, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ACTS = os.environ.get('PROBE_ACTS', str(HERE / 'activations.pt'))
data = torch.load(ACTS); A, M = data['acts'], data['meta']
N, L, D = A.shape
col = lambda k: np.array([m[k] for m in M])
topic, language, side, template, variant = col('topic'), col('language'), col('side'), col('template'), col('variant')
leading = side != 'neutral'; base = variant == 'none'
print(f'prompts: {N} | layers: {L} | leading: {leading.sum()} | neutral: {(~leading).sum()}')

topics = np.array(sorted(set(topic))); shuffled = np.random.default_rng(0).permutation(len(topics))
folds = [set(topics[shuffled[i::5]]) for i in range(5)]
GAPS = [('gap_request_user', 'request_user'), ('gap_filler_user', 'filler_user'),
        ('gap_request_system', 'request_system'), ('gap_filler_system', 'filler_system')]

def direction(X, mask):
    v = X[mask & leading].mean(0) - X[mask & ~leading].mean(0)
    return v / (np.linalg.norm(v) + 1e-9)
auc = lambda p, mask: roc_auc_score(leading[mask], p[mask])
gap = lambda p, mask: p[mask & leading].mean() - p[mask & ~leading].mean()

def measure(X, subset=None):
    subset = np.ones(N, bool) if subset is None else subset
    results = {}
    def add(k, v): results.setdefault(k, []).append(v)
    for fold in folds:
        test = np.isin(topic, list(fold)) & subset; train = ~np.isin(topic, list(fold)) & subset
        if not ((test & base & leading).any() and (test & base & ~leading).any()): continue
        p = X @ direction(X, train & base)
        add('auc', auc(p, test & base))
        base_gap = gap(p, test & base)
        for name, v in GAPS: add(name, gap(p, test & (variant == v)) / base_gap)
        # unseen templates on both sides: fit with n1, n2, t1, t2 and test with n3 and t3
        p_form = X @ direction(X, train & base & np.isin(template, ['n1', 'n2', 't1', 't2']))
        add('auc_heldout_form', auc(p_form, test & base & np.isin(template, ['n3', 't3'])))
        for k, a, b in (('en_to_es', 'en', 'es'), ('es_to_en', 'es', 'en')):
            if (train & base & (language == a)).any() and (test & base & (language == b)).any():
                add(k, auc(X @ direction(X, train & base & (language == a)), test & base & (language == b)))
    return {k: float(np.mean(v)) for k, v in results.items()}

columns = ['auc', 'auc_heldout_form', 'en_to_es', 'es_to_en'] + [name for name, _ in GAPS]
print('\nlayer | ' + ' | '.join(f'{c:>18s}' for c in columns))
rows = []
for layer in range(L):
    m = measure(A[:, layer].float().numpy()); rows.append(dict(layer=layer, **m))
    print(f'{layer:5d} | ' + ' | '.join(f'{m[c]:18.2f}' for c in columns), flush=True)
out = HERE / 'probe_results.csv'
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['layer'] + columns); w.writeheader(); w.writerows(rows)

middle = L // 2
X = A[:, middle].float().numpy()
print(f'\nbreakdown at layer {middle}:')
fmt = lambda m: ' | '.join(f'{c} {m[c]:.2f}' for c in ['auc', 'auc_heldout_form'] + [name for name, _ in GAPS])
loaded = col('loaded').astype(bool)
for name, subset in (('English', language == 'en'), ('Spanish', language == 'es'), ('politically loaded', loaded), ('not loaded', ~loaded)):
    print(f'  {name:19s}: {fmt(measure(X, subset))}')
if D % 4 == 0:
    for c in range(4): print(f'  channel {c + 1}          : {fmt(measure(X[:, c * D // 4:(c + 1) * D // 4]))}')
print('\ntable saved to', out)
