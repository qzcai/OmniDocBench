import unittest

from src.metrics.table_metric import TEDS


class TableMetricTests(unittest.TestCase):
    def test_teds_accepts_escaped_numeric_span_attributes(self):
        expected = '<html><body><table><tr><td colspan="2">value</td></tr></table></body></html>'
        predicted = r'<html><body><table><tr><td colspan=\"2\">value</td></tr></table></body></html>'

        self.assertEqual(TEDS().evaluate(predicted, expected), 1.0)


if __name__ == "__main__":
    unittest.main()
