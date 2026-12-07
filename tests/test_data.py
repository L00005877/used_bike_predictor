import unittest
import pandas as pd


class TestCleanedBikeData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv("data/bikes_cleaned.csv")

    def test_dataset_is_not_empty(self):
        self.assertGreater(len(self.df), 0)

    def test_required_columns_exist(self):
        required = [
            "age_years",
            "kms_ridden",
            "condition_score",
            "price"
        ]
        for column in required:
            self.assertIn(column, self.df.columns)

    def test_no_missing_values(self):
        self.assertFalse(self.df.isnull().any().any())

    def test_no_duplicate_rows(self):
        self.assertFalse(self.df.duplicated().any())

    def test_age_and_mileage_are_non_negative(self):
        self.assertTrue((self.df["age_years"] >= 0).all())
        self.assertTrue((self.df["kms_ridden"] >= 0).all())

    def test_condition_score_is_valid(self):
        self.assertTrue(
            self.df["condition_score"].between(1, 5).all()
        )

    def test_prices_are_positive(self):
        self.assertTrue((self.df["price"] > 0).all())


if __name__ == "__main__":
    unittest.main()
