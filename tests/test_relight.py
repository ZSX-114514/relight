"""relight 的冒烟测试。现场造图，不依赖任何素材。
"""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(os.path.dirname(HERE), "relight.py")


def make_input(path, w=240, h=180):
    """左亮右暗的渐变 + 一个亮点，模拟"单光源、一侧压暗"的图。"""
    XX, _ = np.meshgrid(np.arange(w), np.arange(h))
    a = np.zeros((h, w, 3), np.float32)
    base = (0.10 + 0.45 * (1 - XX / w))
    a[..., 0] = base
    a[..., 1] = base * 0.9
    a[..., 2] = base * 0.8
    a[40:60, 20:40] = [0.95, 0.85, 0.7]
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path)


class Relight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="relight-")
        self.src = os.path.join(self.tmp, "in.png")
        self.dst = os.path.join(self.tmp, "out.png")
        make_input(self.src)

    def tearDown(self):
        for f in os.listdir(self.tmp):
            os.remove(os.path.join(self.tmp, f))
        os.rmdir(self.tmp)

    def run_cli(self, extra=None):
        return subprocess.run([sys.executable, "-X", "utf8", SCRIPT, self.src, self.dst]
                              + (extra or []), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")

    def test_writes_output_of_same_size(self):
        p = self.run_cli()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(os.path.exists(self.dst))
        src = Image.open(self.src)
        dst = Image.open(self.dst)
        self.assertEqual(src.size, dst.size)

    def test_darken_lowers_right_half(self):
        p = self.run_cli(["--darken", "0.6", "--shadow-cool", "0"])
        self.assertEqual(p.returncode, 0, p.stderr)
        src = np.asarray(Image.open(self.src), np.float32) / 255.0
        dst = np.asarray(Image.open(self.dst), np.float32) / 255.0
        w = src.shape[1]
        right_src = src[:, w // 2:].mean()
        right_dst = dst[:, w // 2:].mean()
        self.assertLess(right_dst, right_src)

    def test_all_effects_off_is_near_identity(self):
        p = self.run_cli(["--lamp", "0", "--darken", "0", "--shadow-cool", "0",
                          "--rim", "0", "--bloom", "0", "--vignette", "0", "--grain", "0",
                          "--warm-r", "1", "--warm-b", "1", "--cool-r", "1",
                          "--cool-g", "1", "--cool-b", "1"])
        self.assertEqual(p.returncode, 0, p.stderr)
        src = np.asarray(Image.open(self.src), np.float32)
        dst = np.asarray(Image.open(self.dst), np.float32)
        self.assertLess(np.abs(src - dst).max(), 2.0)   # 只剩取整误差

    def test_report_prints_numbers(self):
        p = self.run_cli(["--report"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("左右亮度比", p.stdout)
        self.assertIn("处理后", p.stdout)


if __name__ == "__main__":
    unittest.main()
