"""Build the Member C tables and figures from a PyGOS-Net checkout."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


MODELS = ('Baseline', '+DCB', '+HN', 'Full')
NAMES = dict(zip(('baseline', 'plus_dcb', 'plus_hardneg', 'pygos_net'), MODELS))
COLORS = dict(zip(MODELS, ('#738299', '#007E87', '#BF7231', '#6C4AAA')))
FORMAL = 'experiments/final_ablation_epoch200_20261211'
MAIN = 'experiments/final_ablation_epoch200_20261215/summary.csv'
VALID = 'experiments/final_ablation_epoch200_20261216/validation.csv'
PAIR = 'experiments/final_ablation_epoch200_20261216/paired.csv'
EXTRA = 'results/a_seed45_46_epoch200_20261215'
TEST = 'results/final_test_20261216/test_results.csv'
TUNE = 'experiments/final_validation_diagnostics_20261213/tuning'
B_RHO = 'results/b_rho_full_epoch200_20261215'


def read_csv(root, name):
    with (root / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def read_json(root, name):
    return json.loads((root / name).read_text(encoding='utf-8-sig'))


def write_csv(output, name, rows):
    with (output / name).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def equal(a, b, tolerance=2e-5):
    assert math.isclose(float(a), float(b), abs_tol=tolerance), (a, b)


def per_seed(root, path, split):
    data = {}
    for row in read_csv(root, path):
        key = (int(row['seed']), NAMES[row['model']])
        assert key not in data and int(row['n']) == 146
        data[key] = dict(split=split, seed=key[0], model=key[1], checkpoint_epoch=int(row['epoch']),
                         mae=float(row['mae']), rmse=float(row['rmse']), n_images=146,
                         stage=row['stage'], source=path)
    return data


def aggregate(data, seeds, cohort):
    summaries = []
    for model in MODELS:
        group = [data[(seed, model)] for seed in seeds]
        row = dict(cohort=cohort, model=model, n_seeds=len(seeds), seeds=' '.join(map(str, seeds)))
        for metric in ('mae', 'rmse'):
            values = [item[metric] for item in group]
            row[f'{metric}_mean'] = mean(values)
            row[f'{metric}_sample_sd'] = stdev(values)
        summaries.append(row)
    return summaries


def formal_tables(root, output):
    val = per_seed(root, VALID, 'Validation')
    test = per_seed(root, TEST, 'Test')
    expected = {(seed, model) for seed in range(42, 47) for model in MODELS}
    assert set(val) == set(test) == expected
    for key in expected:
        assert val[key]['checkpoint_epoch'] == test[key]['checkpoint_epoch']
    main = aggregate(val, range(42, 45), 'Original three-seed validation')
    for actual, published in zip(main, read_csv(root, MAIN)):
        for metric in ('mae', 'rmse'):
            equal(actual[f'{metric}_mean'], published[f'{metric}_mean'])
            equal(actual[f'{metric}_sample_sd'], published[f'{metric}_sd'])
    paired = []
    published_pairs = {int(row['seed']): row for row in read_csv(root, PAIR)
                       if (row['model'], row['reference']) == ('pygos_net', 'baseline')}
    for seed in range(42, 47):
        base, full = (val[seed, model] for model in ('Baseline', 'Full'))
        row = dict(seed=seed, baseline_epoch=base['checkpoint_epoch'], full_epoch=full['checkpoint_epoch'],
                   source=VALID, pair_origin=EXTRA + '/a_seed45_46_summary.csv' if seed >= 45 else VALID)
        for metric in ('mae', 'rmse'):
            delta = full[metric] - base[metric]
            equal(delta, published_pairs[seed][metric])
            row.update({f'baseline_{metric}': base[metric], f'full_{metric}': full[metric], f'delta_{metric}': delta})
        row['delta_score'] = row['delta_mae'] + row['delta_rmse']
        equal(row['delta_score'], published_pairs[seed]['score'])
        paired.append(row)
    tests = []
    for seeds, file, title in [(range(42, 45), 'original_three_seed_summary.csv', 'Original three-seed test'),
                               (range(42, 47), 'test_summary.csv', 'Extended five-seed test')]:
        selected = aggregate(test, seeds, title)
        for row, published in zip(selected, read_csv(root, f'results/final_test_20261216/{file}')):
            for metric in ('mae', 'rmse'):
                equal(row[f'{metric}_mean'], published[f'{metric}_mean'])
                equal(row[f'{metric}_sample_sd'], published[f'{metric}_std'])
        tests.extend(selected)
    write_csv(output, 'table_A_validation.csv', main)
    write_csv(output, 'table_test.csv', tests)
    write_csv(output, 'figure_B_paired_data.csv', paired)
    write_csv(output, 'validation_and_test_per_seed.csv', [*val.values(), *test.values()])
    return main, paired, tests


def history(root, path, end=None):
    items = read_csv(root, path)
    if end:
        items = items[:end]
        assert len(items) == end
    assert [int(row['epoch']) for row in items] == list(range(1, len(items) + 1)), path
    best = min(items, key=lambda row: float(row['selection_score']))
    tail = [float(row['selection_score']) for row in items[-20:]]
    return dict(epoch=int(best['epoch']), mae=float(best['val_mae']), rmse=float(best['val_rmse']),
                score=float(best['selection_score']), last_score=float(items[-1]['selection_score']),
                last20_mean=mean(tail), last20_sample_sd=stdev(tail))


def tuning_table(root, output):
    records = []

    def add(study, field, model, seed, value, budget, window, checkpoint, metrics, source, note='', threshold=0.50):
        row = dict(study=study, configuration_field=field, model=model, seed=seed, value=value,
                   training_budget_epochs=budget, analyzed_epochs=window, checkpoint=checkpoint,
                   checkpoint_epoch='', inference_threshold=threshold, mae='', rmse='', score='',
                   last_score='', last20_mean='', last20_sample_sd='', source=source, note=note)
        for key, value in metrics.items():
            row['checkpoint_epoch' if key == 'epoch' else key] = value
        equal(float(row['mae']) + float(row['rmse']), row['score'])
        records.append(row)

    source = f'{TUNE}/run-summary.csv'
    fields = {'feature_background_factor': 'model.kwargs.feature_background_factor',
              'dcb_mix': 'model.kwargs.dcb_mix', 'lambda_bg': 'loss.kwargs.lambda_bg'}
    for row in read_csv(root, source):
        values = {key: float(row[f'best_{key}']) for key in ('epoch', 'mae', 'rmse', 'score')}
        values['epoch'] = int(values['epoch'])
        values.update(last_score=float(row['last_score']), last20_mean=float(row['last20_mean']),
                      last20_sample_sd=float(row['last20_sample_sd']))
        note = f"{row['run_type']}, {row['run_id']}, {row['gpu']}"
        add('Training sweep', fields[row['parameter']], row['model'], row['seed'], row['value'],
            row['budget_epochs'], row['analyzed_epochs'], 'best', values, source, note)

    source = f'{TUNE}/checkpoint-thresholds.csv'
    for row in read_csv(root, source):
        if row['tier'] != 'all':
            continue
        values = {key: float(row[key]) for key in ('mae', 'rmse', 'score')}
        values['epoch'] = int(row['epoch'])
        add('Feature factor × threshold' if row['study'].endswith('2x2') else 'Fixed-checkpoint threshold sweep',
            'evaluation mask threshold', row['model'], row['seed'], row['output_mask_threshold'],
            row['training_epochs'], row['training_epochs'], row['checkpoint'], values, source,
            f"feature_background_factor={row['feature_background_factor']}", row['output_mask_threshold'])

    source = 'experiments/abc_pilot_50_20261213/a_encoder_lr_summary.json'
    for row in read_json(root, source):
        for setting in ('control', 'trial'):
            item = row['historical_control_epochs_1_50'] if setting == 'control' else row['trial']
            env = row[f'{setting}_environment']['gpu']
            add('Encoder learning rate pilot', 'training.encoder_lr', row['model'], row['seed'],
                1e-5 if setting == 'control' else 3e-6, 200 if setting == 'control' else 50, 50, 'best',
                dict(epoch=item['best_epoch'], mae=item['val_mae'], rmse=item['val_rmse'], score=item['best_score'],
                     last20_mean=item['epochs_31_50_mean'], last20_sample_sd=item['epochs_31_50_sample_sd']),
                source, f'{setting}; {env}; historical cross-device comparison')
    for model, folder, budgets in [('Baseline', 'abc_baseline_lr_paired', (100, 200)),
                                  ('Full', 'abc_full_lr_paired', (200,))]:
        for budget in budgets:
            for setting, lr in [('control', 1e-5), ('tuned', 3e-6)]:
                source = f'experiments/{folder}/epoch_{budget}/{setting}/history.csv'
                add('Paired encoder learning rate', 'training.encoder_lr', model, 42, lr, budget, budget,
                    'best', history(root, source, budget), source, 'Matched RTX 3050 environment')

    for row in read_csv(root, 'results/c_rho_summary.csv'):
        model = NAMES[row['control']]
        source = f'{FORMAL}/{row["control"]}/history.csv'
        add('C mining fraction pilot', 'loss.kwargs.rho', model, 42, .10, 200, 50, 'best',
            history(root, source, 50), source, 'Formal run prefix; RTX 4050')
        source = 'results/c_rho_summary.csv'
        values = {key: float(row[key]) for key in ('mae', 'rmse', 'late_mean', 'late_sample_sd')}
        values.update(epoch=int(row['best_epoch']), score=float(row['best_score']))
        values['last20_mean'] = values.pop('late_mean')
        values['last20_sample_sd'] = values.pop('late_sample_sd')
        folder = 'snapshot_backup_epoch50' if model == 'Full' else 'snapshot'
        pilot_history = f'results/{row["run"]}/{folder}/history.csv'
        if (root / pilot_history).is_file():
            logged = history(root, pilot_history, 50)
            equal(values['score'], logged['score'])
            values['last_score'] = logged['last_score']
            source += f' | {pilot_history}'
        add('C mining fraction pilot', 'loss.kwargs.rho', model, 42, .05, 50, 50, 'best', values, source,
            'Original Colab Tesla T4 pilot; separate from the later 100-epoch experiment')

    full100 = 'results/c_rho_full/snapshot/history.csv'
    add('C Full 100-epoch follow-up', 'loss.kwargs.rho', 'Full', 42, .05, 100, 100, 'best',
        history(root, full100, 100), full100, 'Epochs 1–80 on Tesla T4; epochs 81–100 on local CPU')
    source = f'{FORMAL}/pygos_net/history.csv'
    add('C Full 100-epoch follow-up', 'loss.kwargs.rho', 'Full', 42, .10, 200, 100, 'best',
        history(root, source, 100), source, 'RTX 4050 historical prefix; hardware differs')
    hn100 = root.parent / 'results_100/c_rho_plus_hn/snapshot/history.csv'
    if hn100.is_file():
        source = '../results_100/c_rho_plus_hn/snapshot/history.csv'
        add('C +HN 100-epoch follow-up', 'loss.kwargs.rho', '+HN', 42, .05, 100, 100, 'best',
            history(root, source, 100), source, 'Local Colab export; Tesla T4')
        source = f'{FORMAL}/plus_hardneg/history.csv'
        add('C +HN 100-epoch follow-up', 'loss.kwargs.rho', '+HN', 42, .10, 200, 100, 'best',
            history(root, source, 100), source, 'RTX 4050 historical prefix; hardware differs')
    for value in ('0.10', '0.05'):
        source = f'{B_RHO}/rho_{value}/snapshot/history.csv'
        add('B paired Full mining fraction', 'loss.kwargs.rho', 'Full', 42, value, 200, 200, 'best',
            history(root, source, 200), source, 'Matched RTX 4050 environment; independent control')
    write_csv(output, 'table_B_tuning.csv', records)
    return records


def save(fig, output, stem):
    for extension in ('pdf', 'png'):
        fig.savefig(output / f'{stem}.{extension}', dpi=360, facecolor='white')
    plt.close(fig)


def figures(output, main, paired):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#687581', 'axes.linewidth': .65, 'text.color': '#19232E',
                         'axes.labelcolor': '#283748', 'xtick.color': '#384859', 'ytick.color': '#384859'})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35), layout='constrained')
    for i, (ax, metric) in enumerate(zip(axes, ('mae', 'rmse'))):
        values = [row[f'{metric}_mean'] for row in main]
        deviations = [row[f'{metric}_sample_sd'] for row in main]
        bars = ax.bar(MODELS, values, width=.60, color=[COLORS[name] for name in MODELS], yerr=deviations,
                      capsize=3, error_kw={'lw': .85, 'capthick': .85, 'ecolor': '#172633'})
        ax.set_title(f'({chr(97 + i)})  {metric.upper()}', loc='left', fontweight='bold')
        for bar, value, dev in zip(bars, values, deviations):
            ax.annotate(f'{value:.2f}', (bar.get_x() + bar.get_width()/2, value + dev),
                        xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=8)
        ax.set_ylabel(f'{metric.upper()} (penguins per image)')
        ax.set_ylim(0, 24.6 if metric == 'mae' else 48)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(axis='y', color='#DFE6EC', linewidth=.65)
        ax.set_axisbelow(True)
    save(fig, output, 'figure_A_validation_ablation')

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.55), layout='constrained')
    symbols = ('o', 's', '^', 'D', 'P')
    handles = [Line2D([0], [0], color='#677487', marker=symbol, label=str(row['seed']), lw=.9,
                      ls='-' if row['seed'] <= 44 else '--', markersize=5) for row, symbol in zip(paired, symbols)]
    for i, (ax, metric) in enumerate(zip(axes, ('mae', 'rmse'))):
        for row, symbol in zip(paired, symbols):
            points = [row[f'baseline_{metric}'], row[f'full_{metric}']]
            ax.plot([0, 1], points, color='#8190A1', lw=.95, ls='-' if row['seed'] <= 44 else '--')
            for x, y, model in zip([0, 1], points, ('Baseline', 'Full')):
                ax.scatter(x, y, marker=symbol, s=33, c=COLORS[model], edgecolors='white', linewidths=.7, zorder=4)
        ax.set_xticks([0, 1], ['Baseline', 'Full'])
        ax.set_xlim(-.25, 1.25)
        ax.set_title(f'({chr(97 + i)})  {metric.upper()}', loc='left', fontweight='bold')
        ax.set_ylabel(f'{metric.upper()} (penguins per image)')
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='y', color='#DFE6EC', linewidth=.65)
        ax.set_axisbelow(True)
    fig.legend(handles=handles, title='Seed', loc='outside lower center', ncol=5, frameon=False)
    save(fig, output, 'figure_B_paired_validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main, paired, tests = formal_tables(args.repo, args.output)
    tuning = tuning_table(args.repo, args.output)
    figures(args.output, main, paired)
    print('Table A', main, '\nPaired', paired, '\nTest', tests, '\nTuning rows', len(tuning))


if __name__ == '__main__':
    main()
