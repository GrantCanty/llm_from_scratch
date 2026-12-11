"""Notebook-friendly plots of training_history; no training state is changed."""
import math


def plot_training_history(history, *, parameters=None, x_axis='tokens', title=None, detailed=False):
    """Return (figure, axes) for recorded optimizer updates.

    parameters: parameter names to compare, or None for all matrix parameters.
    x_axis: 'tokens' (millions of scored tokens) or 'updates'. Missing norm
    samples are omitted. Ratios for zero pre-step weights are omitted because
    their epsilon-based values are not useful relative-change measurements.
    """
    import matplotlib.pyplot as plt

    rows = list(history)
    if not rows:
        raise ValueError('history is empty; run training first')
    if x_axis not in ('tokens', 'updates'):
        raise ValueError("x_axis must be 'tokens' or 'updates'")
    key, scale, xlabel = (('scored_tokens', 1e6, 'Scored tokens (millions)')
                          if x_axis == 'tokens' else ('update', 1, 'Optimizer update'))
    x = lambda row: row[key] / scale
    samples = [row for row in rows if row.get('update_norms') is not None]
    available = dict.fromkeys(name for row in samples
                              for name in row['update_norms']['parameters'])
    if parameters is None:
        parameters = [name for name in available if any(
            row['update_norms']['parameters'].get(name, {}).get('parameter_kind') == 'matrix'
            for row in samples)]
    else:
        parameters = list(parameters)
        unknown = set(parameters) - available.keys()
        if unknown:
            raise ValueError(f'No norm samples for parameters: {sorted(unknown)}')

    legend_rows = math.ceil((len(parameters) + 1) / 3)
    fig, axes = plt.subplots(3 if detailed else 2, 3,
        figsize=(18, (12 if detailed else 9) + .2 * legend_rows), constrained_layout=True)
    if detailed:
        loss_ax, grad_ax, lr_ax, clip_ax, ratio_ax, norm_ax, parameter_grad_ax, parameter_update_ax, speed_ax = axes.flat
    else:
        loss_ax, grad_ax, lr_ax, ratio_ax, norm_ax, speed_ax = axes.flat

    def line(ax, entries, field, label, *, log=False, **kwargs):
        points = [(x(row), values.get(field)) for row, values in entries]
        points = [(a, b) for a, b in points
                  if b is not None and math.isfinite(b) and (not log or b > 0)]
        if points:
            a, b = zip(*points)
            ax.plot(a, b, label=label, **kwargs)
            if log:
                ax.set_yscale('log')

    all_rows = [(row, row) for row in rows]
    line(loss_ax, all_rows, 'loss', 'Training update loss')
    line(grad_ax, all_rows, 'grad_norm', 'Gradient norm', log=True)
    if detailed:
        line(grad_ax, all_rows, 'grad_norm_after_clipping', 'After clipping', log=True, alpha=.7)
        line(loss_ax, all_rows, 'val_loss', 'Validation evaluation loss', marker='.')
    line(grad_ax, all_rows, 'clip_threshold', 'Adaptive clipping threshold',
         log=True, color='tab:red', linestyle='--')
    clipped_rows = [(row, row) for row in rows if row.get('was_clipped')]
    line(grad_ax, clipped_rows, 'grad_norm', 'Clipped updates', log=True,
         color='tab:red', marker='x', linestyle='none')
    for index in range(max(len(row.get('learning_rates', [])) for row in rows)):
        line(lr_ax, [(row, {'lr': row['learning_rates'][index]}) for row in rows
                     if index < len(row.get('learning_rates', []))], 'lr', _optimizer_label(rows, index))

    if detailed:
        line(clip_ax, all_rows, 'clip_factor', 'Applied clipping factor')
        line(clip_ax, all_rows, 'clipping_fraction', 'Cumulative fraction clipped', linestyle='--')
        clip_ax.set_ylim(-.02, 1.02)

    sampled = [(row, row['update_norms']) for row in samples]
    line(ratio_ax, [(row, value) for row, value in sampled if value['weight_norm'] > 1e-12],
         'update_to_weight_ratio', 'Global', log=True, color='black', linewidth=2)
    for name in parameters:
        entries = [(row, row['update_norms']['parameters'][name]) for row in samples
                   if name in row['update_norms']['parameters']]
        line(ratio_ax, [(row, value) for row, value in entries if value['weight_norm'] > 1e-12],
             'update_to_weight_ratio', name, log=True, marker='.', markersize=4)
        if detailed:
            line(parameter_grad_ax, entries, 'grad_norm_after_clipping', name, log=True, marker='.', markersize=3)
            line(parameter_update_ax, entries, 'update_norm', name, log=True, marker='.', markersize=3)
    update_ax = norm_ax.twinx()
    line(norm_ax, sampled, 'weight_norm', 'Global weight norm', color='tab:blue')
    line(update_ax, sampled, 'update_norm', 'Global update norm', color='tab:orange')
    update_ax.set_ylabel('Update L2 norm (right)', color='tab:orange')
    update_ax.tick_params(axis='y', colors='tab:orange')
    norm_ax.tick_params(axis='y', colors='tab:blue')
    norm_ax.yaxis.label.set_color('tab:blue')
    # Linear axes show warmup from zero and independently resolve both trends.
    update_ax.set_ylim(bottom=0)

    # Snapshot copies affect sampled-step timing; show them as a separate series.
    for sampled_step, label in ((False, 'Unsampled steps'), (True, 'Norm-sampled steps')):
        line(speed_ax, [(row, row) for row in rows
                        if (row.get('update_norms') is not None) == sampled_step],
             'tokens_per_second', label, marker='.', linestyle='none', alpha=.6)

    headings = [
        ('Training loss', 'Cross entropy'),
        ('Gradient norm (before clipping)', 'L2 norm'),
        ('Learning rate', 'Learning rate'),
        ('Actual update / pre-step weight norm', 'Ratio'),
        ('Global weight and update norms', 'Weight L2 norm (left)'),
        ('Training throughput', 'Scored tokens / second'),
    ]
    if detailed:
        headings = headings[:3] + [('Gradient clipping', 'Factor / fraction')] + headings[3:5] + [
            ('Sampled per-parameter gradients (after clipping)', 'Gradient L2 norm'),
            ('Sampled per-parameter actual updates', 'Update L2 norm'), headings[5]]
    for ax, (heading, ylabel) in zip(axes.flat, headings):
        ax.set(title=heading, xlabel=xlabel, ylabel=ylabel)
        ax.grid(True, alpha=.25)
        if detailed:
            _shade_phases(ax, rows, x, labels=ax is lr_ax)
            if ax is lr_ax:
                ax.set_title(heading, pad=30)
        if ax is ratio_ax and ax.lines:
            fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center',
                       ncols=3, fontsize=7, title='Selected parameters: shared across parameter diagnostics')
        elif detailed and (ax is parameter_grad_ax or ax is parameter_update_ax):
            if not ax.lines:
                ax.text(.5, .5, 'No recorded parameter samples', ha='center', va='center', transform=ax.transAxes)
        elif ax.lines:
            ax.legend(fontsize=7)
        else:
            ax.text(.5, .5, 'No recorded data', ha='center', va='center', transform=ax.transAxes)
    norm_lines = norm_ax.lines + update_ax.lines
    if norm_lines:
        norm_ax.legend(norm_lines, [item.get_label() for item in norm_lines], fontsize=7)
    fig.suptitle(title or 'Training diagnostics')
    return fig, axes


def _optimizer_label(rows, index):
    for row in rows:
        groups = row.get('optimizer_groups', [])
        if index < len(groups) and groups[index].get('optimizer'):
            return f"{groups[index]['optimizer']} [{index}]"
    return f'Group {index}'


def _shade_phases(ax, rows, x, *, labels=False):
    colors = {'warmup': '#f5bc57', 'sustain': '#62bc91', 'constant': '#62bc91',
              'decay': '#79a7dd', 'minimum': '#b29ac9'}
    names = {'warmup': 'Warmup', 'sustain': 'Peak / sustain', 'constant': 'Constant',
             'decay': 'Cooldown', 'minimum': 'LR floor'}
    start = 0
    for end in range(len(rows)):
        phase = rows[start].get('lr_phase')
        if end + 1 < len(rows) and rows[end + 1].get('lr_phase') == phase:
            continue
        if phase in colors:
            left = (x(rows[start-1]) + x(rows[start])) / 2 if start else 0
            right = (x(rows[end]) + x(rows[end+1])) / 2 if end+1 < len(rows) else x(rows[end])
            ax.axvspan(left, right, color=colors[phase], alpha=.13, zorder=-10)
            if labels:
                ax.text((left+right)/2, 1.015, names[phase], transform=ax.get_xaxis_transform(),
                        ha='center', va='bottom', fontsize=7)
        start = end + 1


def validation_extrema(results=None, history=None):
    """Best scheduled validation metrics; final full-loader evaluation is separate."""
    rows = [row for row in (history or []) if row.get('split') == 'validation' and 'eval_batches' in row]
    if not rows and results and len(results) >= 7:
        rows = [dict(scored_tokens=tokens, loss=loss, perplexity=ppl, accuracy=accuracy)
                for tokens, loss, ppl, accuracy in zip(results[6], results[2], results[4], results[5])]
    best = {}
    for field, mode in (('loss', min), ('perplexity', min), ('token_accuracy', max)):
        values = [(row, row.get(field, row.get('accuracy') if field == 'token_accuracy' else None)) for row in rows]
        values = [(row, value) for row, value in values if value is not None and math.isfinite(value)]
        if values:
            row, value = mode(values, key=lambda pair: pair[1])
            best[field] = dict(value=value, update=row.get('update'), scored_tokens=row.get('scored_tokens'))
    return best


def plot_validation_metrics(results, *, title='Validation metrics'):
    """Curves with minimum validation loss/perplexity and maximum token accuracy."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    if not results or len(results) < 7:
        for ax in axes:
            ax.text(.5, .5, 'No evaluation history', transform=ax.transAxes, ha='center')
        return fig, axes
    tokens = results[6]
    fields = ((results[2], 'Validation loss', 'Cross entropy', min),
              (results[4], 'Validation perplexity', 'Perplexity', min),
              (results[5], 'Validation token accuracy', 'Token accuracy', max))
    for ax, (values, heading, ylabel, choose) in zip(axes, fields):
        points = [(x/1e6, y) for x, y in zip(tokens, values) if y is not None and math.isfinite(y)]
        if heading == 'Validation loss':
            train = [(x/1e6, y) for x, y in zip(tokens, results[0]) if y is not None and math.isfinite(y)]
            if train:
                ax.plot(*zip(*train), label='Training evaluation loss', alpha=.7)
        if points:
            ax.plot(*zip(*points), label=heading)
            x, y = choose(points, key=lambda item: item[1])
            text = f"{'Max' if choose is max else 'Min'}: {y:.2%}" if choose is max else f'Min: {y:.4f}'
            ax.scatter([x], [y], color='tab:red', zorder=5)
            left, right = min(a for a, _ in points), max(a for a, _ in points)
            near_right = right > left and x >= left + .8 * (right-left)
            near_left = right > left and x <= left + .2 * (right-left)
            alignment = 'right' if near_right else 'left' if near_left else 'center'
            dx = -5 if near_right else 5 if near_left else 0
            ax.annotate(f'{text}\n{x:.3f}M tokens', xy=(x, y), xytext=(dx, -36 if choose is max and y > .9 else 16),
                        textcoords='offset points', ha=alignment, fontsize=9, fontweight='bold',
                        arrowprops=dict(arrowstyle='->', lw=.8))
            ax.margins(y=.25)
            ax.legend(fontsize=8, loc='best')
        if choose is max:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0, 1)
        elif heading == 'Validation perplexity' and points and all(y > 0 for _, y in points):
            ax.set_yscale('log')
        ax.set(title=heading, xlabel='Cumulative scored tokens (millions)', ylabel=ylabel)
        ax.grid(True, alpha=.2)
    fig.suptitle(title)
    return fig, axes


def plot_position_losses(results):
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), constrained_layout=True)
    samples = results[3] if results and len(results) > 3 else []
    if not samples:
        for ax in axes:
            ax.text(.5, .5, 'No position-loss history', transform=ax.transAxes, ha='center')
        return fig, axes
    arrays = [np.asarray(value.detach().cpu() if hasattr(value, 'detach') else value, dtype=float) for value in samples]
    matrix = np.full((len(arrays), max(len(value) for value in arrays)), np.nan)
    for index, value in enumerate(arrays):
        matrix[index, :len(value)] = value
    counts = np.isfinite(matrix).sum(axis=0)
    mean = np.divide(np.nansum(matrix, axis=0), counts, out=np.full(matrix.shape[1], np.nan), where=counts > 0)
    axes[0].plot(np.arange(len(mean)), mean)
    axes[0].set(title='Mean validation loss by position', xlabel='Input position', ylabel='Cross entropy')
    axes[0].grid(True, alpha=.2)
    heatmap = axes[1].imshow(np.ma.masked_invalid(matrix), aspect='auto', origin='lower', interpolation='nearest')
    axes[1].set(title='Validation loss by position over training', xlabel='Input position', ylabel='Evaluation index')
    fig.colorbar(heatmap, ax=axes[1], label='Cross entropy')
    return fig, axes


def save_training_figures(history, results, directory, *, title=None):
    """Generate and persist the same diagnostics for live training or saved JSON."""
    from pathlib import Path
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    figures = {'validation_metrics.png': plot_validation_metrics(results, title=title or 'Validation metrics')[0]}
    if history:
        figures['training_diagnostics.png'] = plot_training_history(history, title=title, detailed=True)[0]
    figures['validation_loss_by_position.png'] = plot_position_losses(results)[0]
    for filename, figure in figures.items():
        figure.savefig(folder / filename, dpi=140, bbox_inches='tight')
    return figures
