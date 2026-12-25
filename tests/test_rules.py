import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_2x2 import amount_differences, money_amounts, scope_differences


def thb(*values):
    return {("THB", Decimal(v)) for v in values}


class MoneyAmounts(unittest.TestCase):
    def test_formats_normalize_to_same_value(self):
        for text in ("500,000 บาท", "5 แสนบาท", "๕๐๐,๐๐๐ บาท", "500000 THB"):
            with self.subTest(text=text):
                self.assertEqual(money_amounts(text), thb(500000))

    def test_decimal(self):
        self.assertEqual(money_amounts("ค่าธรรมเนียม 10.50 บาท"), thb("10.50"))

    def test_range_keeps_both_ends(self):
        self.assertEqual(money_amounts("100-200 บาท"), thb(100, 200))

    def test_non_money_numbers_ignored(self):
        self.assertEqual(money_amounts("ภายใน 30 วัน อัตรา 2%"), set())


class AmountDifferences(unittest.TestCase):
    # Result is (missing, replaced_or_added).
    def test_same_amount_other_format(self):
        self.assertEqual(amount_differences("500,000 บาท", "5 แสนบาท"), (0, 0))

    def test_missing(self):
        self.assertEqual(amount_differences("ค่าธรรมเนียม 50 บาท", "มีค่าธรรมเนียม"), (1, 0))

    def test_replaced(self):
        self.assertEqual(amount_differences("50 บาท", "60 บาท"), (0, 1))

    @unittest.expectedFailure  # Known limit (T01-P02): repeated amounts are stored once.
    def test_one_of_two_equal_amounts_omitted(self):
        source = "ขั้นต่ำ 50 บาท และเก็บ 50 บาทต่อรายการ"
        self.assertEqual(amount_differences(source, "ขั้นต่ำ 50 บาท")[0], 1)


class ScopeDifferences(unittest.TestCase):
    def test_equivalent_wording(self):
        self.assertEqual(scope_differences("ไม่เกิน 100 บาท", "สูงสุด 100 บาท"), (0, 0))

    def test_reversed_bound(self):
        self.assertEqual(scope_differences("ไม่เกิน 100 บาท", "ขั้นต่ำ 100 บาท"), (0, 1))

    def test_missing_unit(self):
        self.assertEqual(scope_differences("20 บาทต่อรายการ", "20 บาท"), (1, 0))

    def test_changed_unit(self):
        self.assertEqual(scope_differences("20 บาทต่อเดือน", "20 บาทต่อปี"), (0, 1))


if __name__ == "__main__":
    unittest.main()
