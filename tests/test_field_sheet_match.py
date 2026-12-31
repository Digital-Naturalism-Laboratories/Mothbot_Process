"""Matching night folders to field-sheet rows (pipeline/insert_metadata.py).

Run with:  .venv/bin/python -m unittest discover -s tests -v
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.insert_metadata import find_csv_match  # noqa: E402

HEADER = "device_name,site,deploy_date,collect_date,deployment_name,attractor1,attractor2,attractor2"
ROWS = [
    "liftPanga,Santana,10/27/2026,10/29/2026,Madeira_Santana_liftPanga_2026-10-27,UV,white,",
    "liftPanga,Porto_Moniz,10/29/2026,11/2/2026,Madeira_Porto_Moniz_liftPanga_2026-10-29,UV,,green",
    "TalkApe,bigpole,6/1/2026,6/3/2026,MarburgBioBlitz_bigpole_TalkApe_2026-06-01,UV,,",
]


class Match(unittest.TestCase):
    def match(self, folder, rows=ROWS):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = os.path.join(tmp, "sheet.csv")
            with open(sheet, "w", encoding="utf-8") as f:
                f.write("\n".join([HEADER, *rows]) + "\n")
            self.log = io.StringIO()
            with contextlib.redirect_stdout(self.log):
                return find_csv_match(os.path.join(tmp, "Madeira", *folder.split("/")), sheet)

    def test_every_night_of_a_deployment(self):
        for night in ("10-29", "10-30", "10-31", "11-01"):
            self.assertEqual(self.match(f"Porto_Moniz/liftPanga_2026-{night}").get("site"), "Porto_Moniz", night)
        for night in ("10-27", "10-28"):
            self.assertEqual(self.match(f"Santana/liftPanga_2026-{night}").get("site"), "Santana", night)

    def test_moving_day_goes_to_the_site_in_the_folders(self):
        # 29 October is Santana's collect date and Porto Moniz's deploy date.
        self.assertEqual(self.match("Santana/liftPanga_2026-10-29").get("site"), "Santana")
        self.assertEqual(self.match("liftPanga_2026-10-29").get("site"), "Porto_Moniz")

    def test_deployment_name_on_a_folder_above(self):
        for night in ("TalkApe_2026-06-02", "2026-06-02"):
            self.assertEqual(self.match(f"bigpole_TalkApe_2026-06-01/{night}").get("site"), "bigpole", night)

    def test_nothing_outside_the_dates_or_for_another_device(self):
        self.assertEqual(self.match("Porto_Moniz/liftPanga_2026-11-20"), {})
        self.assertIn("no deployment whose deploy_date", self.log.getvalue())
        self.assertEqual(self.match("Porto_Moniz/otherBox_2026-10-30"), {})

    def test_day_first_and_iso_sheets(self):
        for deploy, collect in (("05/10/2026", "07/10/2026"), ("2026-10-05", "2026-10-07"), ("5.10.2026", "7.10.2026")):
            rows = [f"aireTetra,creek,{deploy},{collect},P_creek_aireTetra_2026-10-05,UV,,"]
            self.assertEqual(self.match("creek/aireTetra_2026-10-06", rows).get("site"), "creek", deploy)
            self.assertEqual(self.match("creek/aireTetra_2026-11-06", rows), {}, deploy)

    def test_no_collect_date_matches_by_name_only(self):
        rows = ["aireTetra,creek,10/5/2026,,P_creek_aireTetra_2026-10-05,UV,,"]
        self.assertEqual(self.match("creek/aireTetra_2026-10-05", rows).get("site"), "creek")
        self.assertEqual(self.match("creek/aireTetra_2026-10-06", rows), {})

    def test_repeated_columns_keep_the_filled_one(self):
        self.assertEqual(self.match("Santana/liftPanga_2026-10-28").get("attractor2"), "white")
        self.assertEqual(self.match("Porto_Moniz/liftPanga_2026-10-30").get("attractor2"), "green")


if __name__ == "__main__":
    unittest.main()
