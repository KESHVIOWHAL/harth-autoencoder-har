"""Exoskeleton / rehabilitation mode-controller simulation driven by the stored test predictions.
Every run JSON holds y_true / y_pred for the test subjects of one fold, concatenated in subject order
(windows in time order, 1-s step). The controller receives one predicted activity per second and
switches its assistance mode only when the last K predictions agree on a new mode (debouncing)."""
import json, glob, sys, numpy as np, pandas as pd

R = sys.argv[1]; OUT = sys.argv[2]
CLASSES = ['walking', 'running', 'shuffling', 'stairs (up)', 'stairs (down)', 'standing', 'sitting', 'lying',
           'cycling (sit)', 'cycling (stand)', 'cycling (sit, inactive)', 'cycling (stand, inactive)']
MODE_OF = {'walking': 'Walk', 'running': 'Run', 'shuffling': 'Stand', 'stairs (up)': 'Stair up',
           'stairs (down)': 'Stair down', 'standing': 'Stand', 'sitting': 'Sit', 'lying': 'Sit',
           'cycling (sit)': 'Cycle', 'cycling (stand)': 'Cycle', 'cycling (sit, inactive)': 'Cycle',
           'cycling (stand, inactive)': 'Cycle'}
MODES = ['Stand', 'Sit', 'Walk', 'Run', 'Stair up', 'Stair down', 'Cycle']
c2m = np.array([MODES.index(MODE_OF[c]) for c in CLASSES])
MIN_SEG = 3          # a true mode change counts as a transition only if the new mode lasts >= 3 s

w = pd.read_csv(f'{R}/outputs/windows_per_subject.csv', index_col=0)
splits = json.load(open(f'{R}/outputs/splits.json'))

def controller(pred_modes, K):
    out = np.empty_like(pred_modes); mode = pred_modes[0]
    for t, p in enumerate(pred_modes):
        if p != mode and t >= K - 1 and np.all(pred_modes[t - K + 1:t + 1] == p): mode = p
        out[t] = mode
    return out

def evaluate(true_m, ctrl):
    n = len(true_m); acc = (true_m == ctrl).mean()
    rec = [np.mean(ctrl[true_m == m] == m) for m in range(len(MODES)) if (true_m == m).any()]
    # true transitions
    delays, missed = {m: [] for m in range(len(MODES))}, {m: 0 for m in range(len(MODES))}
    change = np.flatnonzero(np.diff(true_m)) + 1
    starts = np.r_[0, change]; ends = np.r_[change, n]
    for s, e in zip(starts[1:], ends[1:]):
        if e - s < MIN_SEG: continue
        m = true_m[s]; hit = np.flatnonzero(ctrl[s:e] == m)
        if len(hit): delays[m].append(hit[0])
        else: missed[m] += 1
    # switches made by the controller and how many were wrong
    sw = np.flatnonzero(np.diff(ctrl)) + 1
    false_sw = int(np.sum(ctrl[sw] != true_m[sw]))
    return acc, np.mean(rec), delays, missed, len(sw), false_sw

rows = []
for p in sorted(glob.glob(f'{R}/runs/*.json')):
    r = json.load(open(p)); f = r['fold']
    yt = np.array(r['y_true']); yp = np.array(r['y_pred'])
    bounds = np.cumsum([0] + [int(w.loc[s].sum()) for s in splits[f]['test']])
    for K in (1, 2, 3):
        agg = {'acc': [], 'bal': [], 'n': 0, 'sw': 0, 'fsw': 0, 'delays': {m: [] for m in range(7)}, 'missed': {m: 0 for m in range(7)}}
        for a, b in zip(bounds[:-1], bounds[1:]):
            tm = c2m[yt[a:b]]; ctrl = controller(c2m[yp[a:b]], K)
            acc, bal, d, mi, sw, fsw = evaluate(tm, ctrl)
            agg['acc'].append(acc * (b - a)); agg['n'] += b - a; agg['sw'] += sw; agg['fsw'] += fsw
            for m in range(7): agg['delays'][m] += d[m]; agg['missed'][m] += mi[m]
            agg['bal'].append(bal)
        hours = agg['n'] / 3600
        all_d = sum(agg['delays'].values(), []); all_miss = sum(agg['missed'].values())
        row = {'model': r['model'], 'fold': f, 'seed': r['seed'], 'K': K,
               'mode_accuracy': sum(agg['acc']) / agg['n'], 'mode_balanced_acc': float(np.mean(agg['bal'])),
               'false_switches_per_h': agg['fsw'] / hours, 'switches_per_h': agg['sw'] / hours,
               'transition_delay_median_s': float(np.median(all_d)) if all_d else np.nan,
               'transitions_missed_pct': 100 * all_miss / max(1, all_miss + len(all_d)),
               'n_transitions': all_miss + len(all_d)}
        for m, name in [(4, 'stair_up'), (5, 'stair_down')]:
            dd = agg['delays'][m]; mm = agg['missed'][m]
            row[f'{name}_detected_pct'] = 100 * len(dd) / max(1, len(dd) + mm)
            row[f'{name}_delay_median_s'] = float(np.median(dd)) if dd else np.nan
            row[f'{name}_n'] = len(dd) + mm
        rows.append(row)
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/controller_runs.csv', index=False)
order = ['AE-CNN', 'AE-Transformer (original)', 'AE-Transformer (masked)', 'Denoising AE-BiLSTM', 'DeepConvLSTM', 'SVM (features)', 'Random forest (features)']
cols = ['mode_accuracy', 'mode_balanced_acc', 'false_switches_per_h', 'transition_delay_median_s', 'transitions_missed_pct',
        'stair_up_detected_pct', 'stair_up_delay_median_s', 'stair_down_detected_pct', 'stair_down_delay_median_s']
pd.set_option('display.width', 250)
for K in (1, 2, 3):
    print(f'===== K = {K}')
    print(df[df.K == K].groupby('model')[cols].agg(['mean', 'std']).reindex(order).round(3).to_string())
print('transitions per run', df.groupby('K').n_transitions.mean().to_dict(), 'stair_up n', df.stair_up_n.mean(), 'stair_down n', df.stair_down_n.mean())
print('test hours per fold', [round(sum(int(w.loc[s].sum()) for s in sp['test']) / 3600, 2) for sp in splits])
