import os
import sys
import unittest
from contextlib import closing
from unittest.mock import patch

import aftergpu as app

GPU = "GPU-00000000-0000-0000-0000-000000000001"


def telemetry(processes="<processes/>", util="0 %", mig="N/A"):
    return f"""<nvidia_smi_log><gpu><uuid>{GPU}</uuid><product_name>NVIDIA GB10</product_name>
    <mig_mode><current_mig>{mig}</current_mig></mig_mode>
    <utilization><gpu_util>{util}</gpu_util></utilization>{processes}
    <fb_memory_usage><free>N/A</free></fb_memory_usage></gpu></nvidia_smi_log>"""


class Policy(unittest.TestCase):
    def reasons(self, **kw):
        return app.parse_snapshot(telemetry(**kw))[0]["reasons"]

    def test_gb10_idle(self):
        self.assertEqual(self.reasons(), [])

    def test_resident_at_zero_utilization(self):
        self.assertTrue(self.reasons(processes="<processes><process_info/></processes>"))

    def test_missing_processes(self):
        self.assertTrue(self.reasons(processes=""))

    def test_unavailable_processes(self):
        self.assertTrue(self.reasons(processes="<processes>N/A</processes>"))

    def test_unknown_utilization(self):
        self.assertTrue(self.reasons(util="N/A"))

    def test_recent_activity(self):
        self.assertTrue(self.reasons(util="6 %"))

    def test_mig(self):
        self.assertTrue(self.reasons(mig="Enabled"))

    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
    def test_ambiguous_mask(self):
        with self.assertRaises(ValueError):
            app.selected(app.parse_snapshot(telemetry()), None)

    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU})
    def test_uuid_mask(self):
        self.assertEqual(app.selected(app.parse_snapshot(telemetry()), GPU)[0]["uuid"], GPU)

    @unittest.skipUnless(sys.platform == "linux", "Linux abstract sockets required")
    def test_reservation_release(self):
        with closing(app.reserve(GPU)):
            self.assertIsNone(app.reserve(GPU))
        with closing(app.reserve(GPU)) as lease:
            self.assertIsNotNone(lease)


if __name__ == "__main__":
    unittest.main()
