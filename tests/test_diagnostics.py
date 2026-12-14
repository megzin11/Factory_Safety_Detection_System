import unittest

import numpy as np
import torch

import diagnose_xai as diag


class Diagnostics(unittest.TestCase):
    def test_switch_and_absence(self):
        pred = torch.zeros(3, 5, 2)
        pred[:, 4, :] = torch.tensor([[0.8, 0.4], [0.2, 0.9], [0.1, 0.3]])
        pred[2, :2, :] = 20
        actual = diag.selected_scores(pred, 0, (-5, -5, 5, 5))
        torch.testing.assert_close(
            actual, torch.tensor([[0.8, 0.8, 0, 0], [0.2, 0.9, 1, 0], [0.1, 0, 0, 1]])
        )

    def test_random_stream(self):
        args = {"seed": 0, "grid": 4, "random_seeds": 3}
        rng = np.random.default_rng(0)
        expected = [rng.permutation(16) for _ in range(12)][9:]
        np.testing.assert_array_equal(diag.random_orders(args, 3), expected)

    def test_fixed_curve_parity(self):
        def net(x):
            p = torch.zeros(len(x), 5, 2)
            p[:, 4, 0] = x.mean(dim=(1, 2, 3))
            p[:, 4, 1] = 0.95
            return p

        image = np.full((16, 16, 3), 204, np.uint8)
        args = {"imgsz": 16, "grid": 2, "steps": 4, "batch": 3}
        _x, y = diag.measure(
            net, image, (-1, -1, 1, 1), 0, args, [np.arange(4)], "gray"
        )
        cells = np.repeat(np.repeat(np.arange(4).reshape(2, 2), 8, 0), 8, 1)
        scorer = diag.ev.PersonScorer(net, "cpu", 0, 0, 3)
        _, _, d, i = diag.ev.run_curves(
            scorer,
            image,
            image,
            cells,
            np.arange(4),
            np.arange(5),
            float(scorer(image[None])[0]),
        )
        np.testing.assert_allclose(y[:, :, 0], [d, i], atol=1e-6)
        np.testing.assert_allclose(y[:, :, 1], 1.0)
        _, blur = diag.measure(
            net, image, (-1, -1, 1, 1), 0, args, [np.arange(4)], "blur"
        )
        np.testing.assert_allclose(blur[:, :, :2], 1.0)
