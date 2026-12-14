import unittest

import numpy as np
import pandas as pd

from evaluate import prepare, ridge_predict


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=60),
                                   "close": np.arange(60) + 10.0})

    def test_alignment_and_order(self):
        x, y, current, future, dates = prepare(self.frame.iloc[::-1])
        np.testing.assert_allclose(x[0], np.diff(np.log(np.arange(10, 18))))
        self.assertAlmostEqual(y[0], np.log(18 / 17))
        self.assertEqual((current[0], future[0]), (17, 18))
        self.assertTrue(dates.is_monotonic_increasing)

    def test_future_prices_cannot_change_an_earlier_forecast(self):
        def first_test_input(data):
            x, y, *_ = prepare(data)
            return ridge_predict(x[:40], y[:40], x[40:])[0]
        before = first_test_input(self.frame)
        self.frame.loc[48:, "close"] *= 100
        self.assertAlmostEqual(before, first_test_input(self.frame))

    def test_duplicate_dates(self):
        with self.assertRaises(ValueError):
            prepare(pd.concat([self.frame, self.frame.iloc[:1]]))

    def test_invalid_prices(self):
        for price in (0, -1, np.inf, np.nan):
            self.frame.loc[20, "close"] = price
            with self.assertRaises(ValueError):
                prepare(self.frame)


if __name__ == "__main__":
    unittest.main()
