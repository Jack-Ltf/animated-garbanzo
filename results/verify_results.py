"""Verify the MK12 result tables and all training histories using Python 3.9+."""
from collections import Counter
from pathlib import Path
import csv
import json
import math
import re

ROOT = Path(__file__).resolve().parent
FULL, ABL = ROOT / 'gpu_seed42', ROOT / 'ablation_seed42'
MODELS = ('WTC-MobResNet', 'ResNet', 'ShuffleNet')
WTC = ('wtc-no-refinement', 'wtc-no-shortcut', 'wtc-standard-conv')


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b, label):
    require(math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-14),
            f'{label}: {a} differs from {b}')


def scores(row, split, totals):
    prefix = '' if split == 'test' else split + '_'
    tp, fp, tn, fn = [int(row[prefix + k]) for k in ('tp', 'fp', 'tn', 'fn')]
    require(min(tp, fp, tn, fn) >= 0 and (tp + fn, tn + fp) == totals[split],
            f'{split} class totals differ from sample_counts.json')
    return dict(pod=tp / (tp + fn), csi=tp / (tp + fp + fn),
                far=fp / (tp + fp) if tp + fp else None,
                acc=(tp + tn) / (tp + fp + tn + fn))


def check_logs():
    records = {}
    for folder, log in [(FULL, 'training.log'), (ABL, 'training.log'),
                        (ABL, 'training_shuffle_first.log'), (ABL, 'training_shuffle_extended.log')]:
        for line in (folder / log).read_text(encoding='utf-8-sig').splitlines():
            match = re.match(r'(\S+) epoch (\d+)/120\s+val_CSI=(\S+)\s+best_epoch=(\d+)', line)
            if match:
                model, epoch, csi, best = match.groups()
                key = (model, int(epoch))
                require(key not in records, f'Duplicate epoch {key}')
                records[key] = float(csi), int(best)
    return records


def check_run(name, folder, summary, totals, logs):
    history = read_csv(folder / 'history.csv')
    test = read_json(folder / 'test.json')
    require([int(r['epoch']) for r in history] == list(range(1, 121)), f'{name}: missing epoch')
    best, peak = 0, -1.0
    for epoch, row in enumerate(history, 1):
        for split in ('train', 'val'):
            for key, score in scores(row, split, totals).items():
                recorded = row[f'{split}_{key}']
                if score is None:
                    require(recorded == 'NA', f'{name} epoch {epoch}: undefined {key}')
                else:
                    equal(recorded, score, f'{name} epoch {epoch} {split} {key}')
        csi = float(row['val_csi'])
        if csi > peak:
            best, peak = epoch, csi
        logged, logged_best = logs.pop((name, epoch))
        equal(logged, csi, f'{name} epoch {epoch} validation CSI')
        require(logged_best == best, f'{name} epoch {epoch}: checkpoint mismatch')
    require(test['best_epoch'] == best, f'{name}: wrong selected epoch')
    equal(test['best_val_csi'], peak, name)
    require((test['batch_size'], test['warmup'], test['repeats']) == (512, 20, 200),
            f'{name}: timing protocol mismatch')
    for k, v in scores(test, 'test', totals).items():
        equal(test[k], v, f'{name} test {k}')
    for k in ('tp','fp','tn','fn','pod','far','csi','acc','parameters','latency_ms','best_epoch','best_val_csi'):
        equal(test[k], summary[k], f'{name} summary {k}')
    if name in MODELS:
        original = read_json(FULL / name / 'test.json')
        for k in ('tp','fp','tn','fn','pod','far','csi','acc','parameters','best_epoch','best_val_csi'):
            equal(original[k], test[k], f'{name} control {k}')
        equal(original['latency_ms'], test['original_latency_ms'], f'{name} first timing')
        require(history == read_csv(FULL / name / 'history.csv'), f'{name}: control history mismatch')
    print(f"{name:32}  epoch {best:3}  CSI {test['csi']:.4f}  POD {test['pod']:.4f}  FAR {test['far']:.4f}")


def verify():
    cfg, acfg = read_json(FULL / 'config.json'), read_json(ABL / 'config.json')
    require(read_json(FULL / 'sample_fingerprint.json') == acfg['samples'], 'Sample fingerprint mismatch')
    for k in ('seed','batch_size','epochs','lr','weight_decay','warmup_passes','timed_passes'):
        equal(cfg[k], acfg[k], k)
    dates = read_csv(FULL / 'date_split.csv')
    require(len({r['date'] for r in dates}) == len(dates), 'Repeated date')
    counts = read_json(FULL / 'sample_counts.json')
    require(Counter(r['split'] for r in dates) == {k:v['dataset_dates'] for k,v in counts.items()},
            'Date split mismatch')
    totals = {k:(v['retained_1'],v['retained_0']) for k,v in counts.items()}
    runs = read_csv(ROOT / 'Ablation_summary.csv')
    results = {r['variant']:r for r in runs}
    require(len(runs) == len(results) == 10 and set(results) == set(MODELS) | set(acfg['variants']),
            'Unexpected model list')
    logs = check_logs()
    for k, r in results.items():
        folder = ABL / 'controls' / k if k in MODELS else ABL / k
        check_run(k, folder, r, totals, logs)
    require(not logs, 'Unmatched epochs in console logs')
    for filename, keys in [('Table2.csv', MODELS), ('Table3.csv', WTC)]:
        table = read_csv(ROOT / filename)
        require(len(table) == 5, 'Expected five metrics')
        for k in keys:
            col = k if k in MODELS else results[k]['change']
            r = results[k]
            expected = [f"{float(r[field]):.4f}" for field in ('csi','pod','far')]
            expected += [f"{int(r['parameters']) / 1e6:.3f}", f"{float(r['latency_ms']):.3f}"]
            require([row[col] for row in table] == expected, f'{filename}: {col}')
    figure = read_csv(ROOT / 'Figure4.csv')
    require([r['Series'] for r in figure] == ['WTC-MobResNet','KL24'], 'Figure 4 labels')
    for k in ('POD','FAR','CSI'):
        require(figure[0][k] == f"{float(results[MODELS[0]][k.lower()]):.4f}", f'Figure 4 {k}')
    require('10.3390/rs16213965' in figure[1]['Source'], 'Missing KL24 attribution')
    print(f"PASS: {sum(totals['test']):,} test windows, 10 runs, 1,200 epochs, Figure 4 and Tables 2-3.")
    print("KL24 values are external reference data. Hardware timings are checked against recorded values.")


if __name__ == '__main__':
    verify()
