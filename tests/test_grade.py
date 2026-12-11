import tempfile
import unittest

from stock_predictor import grade

from .helpers import make_bars


class GradeTest(unittest.TestCase):
    def test_save_and_grade(self):
        bars = make_bars([0.01, -0.02] * 20)  # 2024-01-01 から
        p = {"symbol": "X", "asOf": bars[3].date, "probUp": 0.3,  # 翌日は -2% → 当たり
             "morning": {"baseClose": bars[2].date, "probUp": 0.8},  # 翌日 +1% → 当たり
             "outlook": {"horizon": 20, "expectedMove": 0.5, "probBigger": 0.9, "expectedMove1w": 0.001}}
        with tempfile.TemporaryDirectory() as d:
            grade.save_history([p, {"symbol": "Y", "error": "x"}], d, today="2024-01-03")
            tally = grade.grade(grade.load_history(d), lambda s: bars)
        self.assertEqual(tally["翌営業日の上げ下げ"], [1, 1])
        self.assertEqual(tally["日本株の今朝の予報"], [1, 1])
        self.assertEqual(tally["5営業日の幅 (±1σ、3回に2回が目安)"], [0, 1])  # 0.1% の幅には収まらない
        self.assertEqual(tally["20営業日の幅 (±1σ、3回に2回が目安)"], [1, 1])


if __name__ == "__main__":
    unittest.main()
