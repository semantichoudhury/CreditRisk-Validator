import io
import unittest

import pandas as pd

from credit_risk import lendingclub as lc


class ParserTests(unittest.TestCase):
    def test_parse_term(self):
        out = lc._parse_term(pd.Series([" 36 months", "60 months", None]))
        self.assertEqual(out.tolist()[:2], [36, 60])

    def test_parse_percent(self):
        out = lc._parse_percent(pd.Series(["13.56%", " 7.9% ", "10"]))
        self.assertAlmostEqual(out.iloc[0], 13.56)
        self.assertAlmostEqual(out.iloc[1], 7.9)

    def test_parse_emp_length(self):
        out = lc._parse_emp_length(pd.Series(["10+ years", "< 1 year", "3 years", "n/a"]))
        self.assertEqual(out.iloc[0], 10)
        self.assertEqual(out.iloc[1], 0)
        self.assertEqual(out.iloc[2], 3)
        self.assertTrue(pd.isna(out.iloc[3]))


# A tiny Lending-Club-shaped CSV covering resolved + unresolved statuses.
_CSV = """loan_amnt,funded_amnt,term,int_rate,grade,emp_length,home_ownership,annual_inc,purpose,dti,delinq_2yrs,revol_util,open_acc,earliest_cr_line,issue_d,loan_status
10000,10000, 36 months,12.5%,B,5 years,RENT,60000,credit_card,15.0,0,45.0%,8,Jan-2005,Jan-2015,Fully Paid
20000,20000, 60 months,18.0%,D,10+ years,MORTGAGE,90000,small_business,25.0,1,80.0%,12,Jun-2000,Jan-2015,Charged Off
15000,15000, 36 months,9.0%,A,2 years,OWN,75000,car,10.0,0,20.0%,6,Mar-2008,Jan-2016,Current
8000,8000, 36 months,14.0%,C,< 1 year,ANY,40000,other,30.0,2,95.0%,4,Feb-2010,Jan-2016,Default
"""


class LoadLendingClubTests(unittest.TestCase):
    def setUp(self):
        self.path = io.StringIO(_CSV)

    def test_keeps_only_resolved_loans_and_builds_target(self):
        df = lc.load_lending_club(self.path, sample_size=None)
        # Fully Paid, Charged Off, Default are resolved; Current is dropped.
        self.assertEqual(len(df), 3)
        self.assertEqual(df["default"].sum(), 2)  # Charged Off + Default

    def test_schema_and_cleaning(self):
        df = lc.load_lending_club(io.StringIO(_CSV), sample_size=None)
        for col in ("annual_income", "loan_amount", "loan_term", "interest_rate",
                    "ead", "origination_pd", "days_past_due", "home_ownership", "purpose"):
            self.assertIn(col, df.columns)
        self.assertTrue((df["loan_term"].isin([36, 60])).all())
        self.assertTrue((df["revolving_utilization"] <= 1.5).all())
        # 'ANY' home ownership is normalised to OTHER.
        self.assertIn("OTHER", set(df["home_ownership"]))
        # Charged Off / Default get a 90+ dpd proxy (Stage 3 backstop).
        self.assertTrue((df.loc[df["default"] == 1, "days_past_due"] >= 90).all())


if __name__ == "__main__":
    unittest.main()
