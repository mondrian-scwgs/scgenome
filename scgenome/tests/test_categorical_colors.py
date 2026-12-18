"""Regression tests for categorical annotation colors."""

import matplotlib
import numpy as np

matplotlib.use('Agg')

import scgenome
from scgenome.plotting.cn_colors import map_categorical_colors


def test_hex_colors_in_a_mapping_are_converted():
    """ Hex strings in a level to color mapping become RGBA floats

    map_categorical_colors moved from heatmap.py into cn_colors.py but kept
    calling cn_colors.hex_to_rgb, which raised NameError for any hex mapping.
    """
    values = np.array(['a', 'b', 'a'])
    level_colors, value_colors = map_categorical_colors(values, {'a': '#ff0000', 'b': '#0000ff'})

    np.testing.assert_allclose(level_colors['a'], [1., 0., 0., 1.])
    np.testing.assert_allclose(level_colors['b'], [0., 0., 1., 1.])
    np.testing.assert_allclose(value_colors[1], [0., 0., 1., 1.])


def test_hex_annotation_cmap_in_heatmap_fig():
    """ A hex annotation cmap draws through the heatmap preset """
    adata = scgenome.datasets.OV2295_HMMCopy_reduced()
    adata = adata[:20].copy()
    adata.obs['group'] = np.where(np.arange(adata.n_obs) % 2 == 0, 'x', 'y')

    scgenome.pl.plot_tcn_heatmap_fig(
        adata, layer_name='state',
        annotation_fields=['group'],
        annotation_cmap={'group': {'x': '#ff0000', 'y': '#0000ff'}})
