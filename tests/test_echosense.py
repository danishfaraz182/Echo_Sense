"""python -m unittest tests.test_echosense -v   (engine tests use the trained model if present)"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from echosense import config as C, synth
from echosense.backends import load_backend, occ_from_act
from echosense.context import ContextProfile
from echosense.engine import EchoEngine, fuse, Ring
from echosense.features import logmel
from echosense.ood import Mahalanobis
from echosense.privacy import audit_directory, payload_is_safe, ui_payload
from echosense.sources import SimSource


class TestCore(unittest.TestCase):
    def test_logmel_shape(self):
        x = synth.activity("speech", np.random.default_rng(0))
        self.assertEqual(logmel(x).shape, (64, 128)); self.assertEqual(logmel(np.stack([x, x])).shape, (2, 64, 128))

    def test_fuse_matches_deck_table(self):
        self.assertAlmostEqual(fuse(0.0, 0.71), 0.66, 2)         # 03:00 typing
        self.assertAlmostEqual(fuse(1.0, 0.03), 1.0, 2)          # glass break at 11:00
        self.assertEqual(fuse(0.0, 0.0), 0.0)                    # normal conversation

    def test_context_surprise(self):
        p = ContextProfile(); typing = np.eye(7)[1]
        self.assertLess(p.surprise(11, typing), 0.1)             # typing is routine at 11:00 (23% likely)
        self.assertGreater(p.surprise(3, typing), 0.5)           # but not at 03:00

    def test_context_learns_slowly(self):
        p = ContextProfile(); before = p.expected(3)[1]
        for _ in range(20): p.update(3, 1)
        self.assertGreater(p.expected(3)[1], before); self.assertLess(p.expected(3)[1], before * 2)

    def test_occupancy_map(self):
        self.assertEqual(occ_from_act(np.eye(7)[6]).argmax(), 3); self.assertEqual(occ_from_act(np.eye(7)[0]).argmax(), 0)

    def test_mahalanobis_flags_outliers(self):
        rng = np.random.default_rng(0); e = rng.normal(size=(600, 8)); y = np.repeat([0, 1, 2], 200)
        m = Mahalanobis().fit(e[:400], y[:400]).calibrate(e[400:])
        self.assertLess(m.score(e[400:]).mean(), 0.15); self.assertGreater(m.score(e[:5] + 12).min(), 0.9)

    def test_ring_is_2s_of_ram(self):
        r = Ring(); r.push(np.ones(1000)); self.assertFalse(r.full); r.push(np.ones(C.WIN_SAMPLES)); self.assertTrue(r.full)
        self.assertEqual(len(r.buf), C.WIN_SAMPLES)


class TestPrivacy(unittest.TestCase):
    def test_ui_payload_holds_no_audio_length_array(self):
        x = synth.activity("speech", np.random.default_rng(1)); p = ui_payload(x, logmel(x))
        self.assertTrue(payload_is_safe(p)); self.assertEqual(len(p["env"]), 128); self.assertEqual((len(p["spec"]), len(p["spec"][0])), (32, 64))
        self.assertFalse(payload_is_safe(dict(raw=x.tolist())))

    def test_audit_finds_audio_and_passes_clean_dirs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(audit_directory(d), []); (Path(d) / "x.wav").write_bytes(b"RIFF"); self.assertEqual(len(audit_directory(d)), 1)

    def test_project_outputs_and_models_hold_no_audio(self):
        self.assertEqual(audit_directory(C.OUT_DIR, C.MODEL_DIR), [])


@unittest.skipIf(load_backend("auto") is None, "train a model first: python -m scripts.train_lite")
class TestEngine(unittest.TestCase):
    def run_engine(self, hour, setup, steps=24, at=None):
        """at=(step, fn): call fn(src) mid-stream, e.g. to inject an event once the 2 s buffer is already full."""
        eng = EchoEngine(load_backend("auto"), ContextProfile(), learn=False); src = SimSource(seed=5, sharpen=10); src.set_hour(hour); setup(src)
        hop = int(C.SR * C.HOP_SEC); out = []
        for i in range(steps):
            if at and i == at[0]: at[1](src)
            out.append(eng.step(src.read(hop), hour))
        return [o for o in out if o]

    def test_quiet_daytime_room_raises_nothing(self):
        r = self.run_engine(11, lambda s: s.force("conversation")); self.assertFalse(any(o["alerting"] for o in r))

    def test_typing_at_3am_alerts_by_context(self):
        r = self.run_engine(3, lambda s: s.force("typing")); self.assertTrue(any(o["raised"] for o in r))
        self.assertIn("Unexpected activity", [o["alert_note"] for o in r if o["raised"]][0])

    def test_glass_break_alerts_by_sound(self):
        r = self.run_engine(11, lambda s: s.force("conversation"), 16, at=(8, lambda s: s.inject("glass_break")))
        self.assertTrue(any(o["raised"] for o in r)); self.assertIn("Acoustic anomaly", [o["alert_note"] for o in r if o["raised"]][0])

    def test_engine_state_is_safe_for_the_browser(self):
        r = self.run_engine(11, lambda s: None, 6); self.assertTrue(payload_is_safe({k: r[-1][k] for k in ("env", "spec")}))


if __name__ == "__main__":
    unittest.main()
