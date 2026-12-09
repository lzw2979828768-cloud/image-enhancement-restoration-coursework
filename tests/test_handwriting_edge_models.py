"""Meaningful checks of identifiability and parameter recovery, not image claims."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from handwriting_edge_models import equivalent_predictions, fit, predict, spatial_fold


class EdgeModelTests(unittest.TestCase):
    def test_binary_mechanisms_are_indistinguishable(self):
        field = np.array([[26., 80., 200.], [255., 160., 40.]])
        silhouette = np.array([[0, 1, 0], [1, 0, 1]])
        mul, add = equivalent_predictions(field, silhouette)
        np.testing.assert_allclose(mul, add, atol=1e-12)
        np.testing.assert_allclose(mul, [[0, 80, 0], [255, 0, 40]])

    def test_midtones_carry_discriminating_information(self):
        # Same paper level and geometry, genuinely different midpoint predictions.
        latent = np.array([0., 50., 100., 150., 200.])
        mul, add = latent * .5, np.clip(latent - 100, 0, 255)
        self.assertEqual(mul[-1], add[-1])
        self.assertGreater(np.max(abs(mul - add)), 40)

    def test_radial_field_recovers_parameters_and_unseen_coordinates(self):
        shape = (120, 160)
        y, x = np.mgrid[0:120:4, 0:160:4]
        parameters = np.array([338., .63, .01, -.02, -83.])
        truth = predict("offset_gaussian_radial", parameters, x, y, shape)
        fitted = fit("offset_gaussian_radial", x.ravel(), y.ravel(), truth.ravel(), shape)
        yv, xv = np.mgrid[1:120:7, 2:160:7]
        np.testing.assert_allclose(predict("offset_gaussian_radial", fitted, xv, yv, shape),
                                   predict("offset_gaussian_radial", parameters, xv, yv, shape), atol=1e-5)

    def test_spatial_blocks_are_not_pixel_random_splits(self):
        config = {"block_size": 64, "folds": 5}
        y, x = np.mgrid[0:64, 64:128]
        self.assertEqual(len(np.unique(spatial_fold(x, y, config))), 1)


if __name__ == "__main__":
    unittest.main()
