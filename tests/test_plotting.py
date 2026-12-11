import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from decoder.plotting import plot_training_history


class PlottingTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_sparse_samples_and_zero_weight_ratios(self):
        rows = []
        for update in range(1, 5):
            value = dict(weight_norm=2., update_norm=.02,
                         update_to_weight_ratio=.01, parameter_kind='matrix')
            sample = dict(value, parameters={'matrix.weight': value, 'bias': dict(
                value, weight_norm=0., update_to_weight_ratio=1e10,
                parameter_kind='bias_or_norm')})
            rows.append(dict(update=update, scored_tokens=update * 1000,
                             loss=3 / update, grad_norm=.5, learning_rates=[.001, .002],
                             tokens_per_second=100, update_norms=sample if update % 2 else None,
                             clip_threshold=.4 if update > 1 else None, was_clipped=update > 1))
        fig, axes = plot_training_history(rows, parameters=['matrix.weight', 'bias'])
        self.assertEqual(len(axes.flat), 6)
        ratio = axes[1, 0]
        self.assertEqual(len(ratio.lines), 2)  # global and matrix; zero bias omitted
        self.assertEqual(list(ratio.lines[0].get_xdata()), [.001, .003])
        self.assertEqual(len(axes[0, 2].lines), 2)
        self.assertEqual([line.get_label() for line in axes[0, 1].lines],
                         ['Gradient norm', 'Adaptive clipping threshold', 'Clipped updates'])
        weight_ax = axes[1, 1]
        update_ax = fig.axes[-1]
        self.assertEqual(weight_ax.get_yscale(), 'linear')
        self.assertEqual(update_ax.get_yscale(), 'linear')
        self.assertEqual(weight_ax.lines[0].get_label(), 'Global weight norm')
        self.assertEqual(update_ax.lines[0].get_label(), 'Global update norm')
        self.assertEqual(update_ax.get_ylabel(), 'Update L2 norm (right)')
        fig.canvas.draw()

    def test_legacy_history_and_validation(self):
        history = [dict(update=1, scored_tokens=1000, loss=2., grad_norm=1.,
                        learning_rates=[.001], tokens_per_second=100)]
        fig, axes = plot_training_history(history, x_axis='updates')
        self.assertEqual(len(axes[1, 0].lines), 0)
        fig.canvas.draw()
        for args, kwargs in (([], {}), (history, {'x_axis': 'bad'}),
                             (history, {'parameters': ['unknown']})):
            with self.assertRaises(ValueError):
                plot_training_history(args, **kwargs)

    def test_validation_best_values_ignore_nonfinite_entries_and_exclude_full_evaluation(self):
        from decoder.plotting import validation_extrema, plot_validation_metrics
        results = ([2., 1.8, 1.7], [], [2.2, 1.5, float('nan')], [],
                   [9., 4., float('inf')], [.1, .3, .2], [1e6, 2e6, 3e6], None)
        best = validation_extrema(results)
        self.assertEqual(best['loss']['value'], 1.5)
        self.assertEqual(best['loss']['scored_tokens'], 2e6)
        self.assertEqual(best['token_accuracy']['value'], .3)
        fig, axes = plot_validation_metrics(results)
        self.assertTrue(any('Min: 1.5000' in text.get_text() for text in axes[0].texts))
        self.assertTrue(any('Min: 4.0000' in text.get_text() for text in axes[1].texts))
        self.assertTrue(any('Max: 30.00%' in text.get_text() for text in axes[2].texts))
        fig.canvas.draw()
        history = [dict(split='validation', eval_batches=1, update=7, scored_tokens=2e6,
                        loss=1.5, perplexity=4., accuracy=.3),
                   dict(split='validation', update=8, scored_tokens=3e6, loss=.5, perplexity=2., accuracy=.8)]
        self.assertEqual(validation_extrema(results, history)['loss']['update'], 7)

    def test_detailed_diagnostics_render_phases_clipping_and_gradient_samples(self):
        parameter = dict(weight_norm=2., update_norm=.02, update_to_weight_ratio=.01,
                         grad_norm_after_clipping=.2, parameter_kind='matrix')
        history = [dict(update=index+1, scored_tokens=(index+1)*100,
            lr_phase=phase, learning_rates=[.001, .002],
            optimizer_groups=[{'optimizer': 'AdamW'}, {'optimizer': 'Muon'}],
            loss=2., grad_norm=.5, grad_norm_after_clipping=.2,
            clip_factor=.4, clipping_fraction=.5, tokens_per_second=100,
            update_norms=dict(weight_norm=2., update_norm=.02, update_to_weight_ratio=.01,
                              parameters={'layer.weight': parameter}))
            for index, phase in enumerate(['warmup', 'sustain', 'decay', 'minimum'])]
        fig, axes = plot_training_history(history, detailed=True)
        self.assertEqual(len(axes.flat), 9)
        self.assertEqual([line.get_label() for line in axes[0, 2].lines], ['AdamW [0]', 'Muon [1]'])
        self.assertEqual(len(axes[2, 0].lines), 1)
        self.assertEqual(len(axes[2, 1].lines), 1)
        self.assertEqual(len(axes[1, 0].lines), 2)
        self.assertEqual([text.get_text() for text in axes[0, 2].texts],
                         ['Warmup', 'Peak / sustain', 'Cooldown', 'LR floor'])
        fig.canvas.draw()
