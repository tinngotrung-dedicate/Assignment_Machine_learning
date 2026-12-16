import numpy as np
import unittest
from pathlib import Path

from src.har import corrupt, load_split, sample_strata
from src.features import _continuous_window_gradient, _features, extract_uci_features, fit_feature_scaler, normalize_features, parity_error
from src.models import BiLSTM, CNN1D
from src.run_aux import DEPTHS
from src.run_bilstm import standardize_sequence
from src.run_clean import load_protocol
from src.run_cnn1d import standardize_channels


class PipelineChecks(unittest.TestCase):
    def test_parity_error_and_shape_guard(self):
        self.assertLess(parity_error(np.array([[1., 2.]]), np.array([[1., 2.00001]])), 0.00002)
        with self.assertRaises(ValueError):
            parity_error(np.zeros((1, 2)), np.zeros((1, 3)))

    def test_reconstructs_official_features(self):
        data = load_split("train")
        actual = extract_uci_features(data["signals"][:4])
        self.assertEqual(actual.shape, (4, 561))
        np.testing.assert_allclose(actual[:, 0], data["signals"][:4, :, 0].mean(axis=1), atol=1e-7)
        names = [line.split(maxsplit=1)[1].strip() for line in Path("data/raw/UCI HAR Dataset/features.txt").read_text().splitlines()]
        gravity_mean = names.index("tGravityAccMag-mean()")
        body_mean = names.index("tBodyAccMag-mean()")
        np.testing.assert_allclose(actual[:, gravity_mean], actual[:, body_mean], atol=1e-7)

    def test_train_feature_scaler_maps_train_extrema_to_unit_range(self):
        raw = np.array([[2., 5.], [4., 5.], [3., 5.]])
        lo, hi = fit_feature_scaler(raw)
        scaled = normalize_features(raw, lo, hi)
        np.testing.assert_allclose(scaled[:, 0], [-1., 1., 0.])
        np.testing.assert_allclose(scaled[:, 1], [-1., -1., -1.])

    def test_derivative_uses_overlap_context(self):
        sequence = np.arange(256, dtype=np.float32)
        windows = np.stack([sequence[i:i + 128] for i in (0, 64, 128)])[..., None]
        result = _continuous_window_gradient(windows, np.ones(3, dtype=int))
        np.testing.assert_allclose(result[:, 1:], 1., atol=1e-5)
        self.assertEqual(result[0, 0, 0], 0.)

    def test_corruption_changes_window_and_sampling_shape(self):
        x = np.ones((2, 128, 9), dtype=np.float32)
        self.assertFalse(np.array_equal(corrupt(x, "noise", .1, np.random.default_rng(1), np.ones(9)), x))
        self.assertEqual(corrupt(x, "sampling", 25, np.random.default_rng(1)).shape, x.shape)

    def test_stratified_subsample_is_repeatable_and_preserves_strata(self):
        labels = np.array([0, 0, 1, 1, 0, 1])
        subjects = np.array([1, 1, 1, 1, 2, 2])
        selected = sample_strata(labels, subjects, .2, 3)
        self.assertEqual(selected.tolist(), sample_strata(labels, subjects, .2, 3).tolist())
        self.assertEqual(len(selected), 4)

    def test_mad_and_iqr_match_matlab_conventions(self):
        window = np.arange(128, dtype=np.float64)[None, :, None]
        data = np.concatenate([window, window * 2, window * 3], axis=2)
        stats = _features(data)
        expected_mad = np.mean(np.abs(data - data.mean(axis=1, keepdims=True)), axis=1)
        expected_iqr = np.percentile(data, 75, axis=1, method="hazen") - np.percentile(data, 25, axis=1, method="hazen")
        np.testing.assert_allclose(stats["mad"], expected_mad, atol=1e-12)
        np.testing.assert_allclose(stats["iqr"], expected_iqr, atol=1e-12)

    def test_protocol_config_loaded_by_runners(self):
        protocol = load_protocol()
        self.assertEqual(protocol["folds"], 5)
        self.assertEqual(DEPTHS[3], tuple(protocol["hidden_layers"]))

    def test_cnn1d_forward_and_channel_standardization(self):
        import torch

        rng = np.random.default_rng(7)
        train_sig = rng.normal(loc=2.0, scale=3.0, size=(16, 128, 9)).astype(np.float32)
        test_sig = rng.normal(loc=10.0, scale=5.0, size=(4, 128, 9)).astype(np.float32)
        tr_out, te_out = standardize_channels(train_sig, test_sig)
        self.assertEqual(tr_out.shape, (16, 9, 128))
        self.assertEqual(te_out.shape, (4, 9, 128))
        np.testing.assert_allclose(tr_out.mean(axis=(0, 2)), 0.0, atol=1e-5)
        np.testing.assert_allclose(tr_out.std(axis=(0, 2)), 1.0, atol=1e-5)
        logits = CNN1D(in_channels=9, classes=6)(torch.from_numpy(tr_out[:2]))
        self.assertEqual(tuple(logits.shape), (2, 6))

    def test_bilstm_forward_and_sequence_standardization(self):
        import torch

        rng = np.random.default_rng(11)
        train_sig = rng.normal(loc=-1.0, scale=2.5, size=(12, 128, 9)).astype(np.float32)
        test_sig = rng.normal(loc=5.0, scale=4.0, size=(4, 128, 9)).astype(np.float32)
        tr_out, te_out = standardize_sequence(train_sig, test_sig)
        self.assertEqual(tr_out.shape, (12, 128, 9))
        self.assertEqual(te_out.shape, (4, 128, 9))
        np.testing.assert_allclose(tr_out.mean(axis=(0, 1)), 0.0, atol=1e-5)
        np.testing.assert_allclose(tr_out.std(axis=(0, 1)), 1.0, atol=1e-5)
        logits = BiLSTM(in_channels=9, classes=6)(torch.from_numpy(tr_out[:2]))
        self.assertEqual(tuple(logits.shape), (2, 6))


if __name__ == "__main__":
    unittest.main()
