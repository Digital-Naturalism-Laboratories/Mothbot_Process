"""The session-folder rule (core/session_folders.py).

Run with:  .venv/bin/python -m unittest discover -s tests -v
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import session_folders as sf  # noqa: E402


def kinds_of(rels, marks=None, project_name="Project"):
    return {rel: k.kind for rel, k in sf.classify_folders(rels, marks, project_name).items()}


class EndsInDate(unittest.TestCase):
    def test_names(self):
        for name in ("2026-08-11", "superDorada_2026-08-11", "night-2026-08-11", "Aquabugs_AB25_prizeViper_2026-11-07"):
            self.assertTrue(sf.ends_in_date(name), name)
        for name in ("Cactus", "CIID_FenceYard", "2026-08-11_extra", "x2026-08-11", "G1", ""):
            self.assertFalse(sf.ends_in_date(name), name)


class Rule(unittest.TestCase):
    def test_tucson_layout(self):
        kinds = sf.classify_folders([
            "DesertHouse/Cactus/superDorada_2026-08-11",
            "DesertHouse/Cactus/superDorada_2026-08-12",
            "DesertHouse/Cactus/superDorada_2026-08-11/reference",  # reference photos
            "DesertHouse/Cactus",  # a stray map photo beside the sessions
        ], project_name="Tucson")
        s = kinds["DesertHouse/Cactus/superDorada_2026-08-11"]
        self.assertEqual(s.kind, sf.SESSION)
        self.assertEqual(s.deployment, "DesertHouse/Cactus")
        self.assertEqual(kinds["DesertHouse/Cactus/superDorada_2026-08-11/reference"].kind, sf.INSIDE_SESSION)
        self.assertEqual(kinds["DesertHouse/Cactus/superDorada_2026-08-11/reference"].session,
                         "DesertHouse/Cactus/superDorada_2026-08-11")
        self.assertEqual(kinds["DesertHouse/Cactus"].kind, sf.HOLDS_SESSIONS)

    def test_nested_dated_folders_take_the_deepest(self):
        # BionicBlitz: <deployment>_2026-06-01/TalkApe_2026-06-01/2026-06-01
        kinds = sf.classify_folders([
            "MarburgBioBlitz_bigpole_TalkApe_2026-06-01/TalkApe_2026-06-01/2026-06-01",
            "MarburgBioBlitz_bigpole_TalkApe_2026-06-01/TalkApe_2026-06-01",
        ])
        deepest = kinds["MarburgBioBlitz_bigpole_TalkApe_2026-06-01/TalkApe_2026-06-01/2026-06-01"]
        self.assertEqual(deepest.kind, sf.SESSION)
        self.assertEqual(deepest.deployment, "MarburgBioBlitz_bigpole_TalkApe_2026-06-01/TalkApe_2026-06-01")
        self.assertEqual(kinds["MarburgBioBlitz_bigpole_TalkApe_2026-06-01/TalkApe_2026-06-01"].kind, sf.HOLDS_SESSIONS)

    def test_session_folders_directly_in_the_project_are_their_own_deployments(self):
        kinds = sf.classify_folders(["superDorada_2026-08-11", "superDorada_2026-08-12"])
        self.assertEqual(kinds["superDorada_2026-08-11"].kind, sf.SESSION)
        self.assertEqual(kinds["superDorada_2026-08-11"].deployment, "superDorada_2026-08-11")

    def test_deployment_folder_named_with_a_date(self):
        kinds = sf.classify_folders(["Deploy_2026-06-01/2026-06-02", "Deploy_2026-06-01/2026-06-03"])
        self.assertEqual(kinds["Deploy_2026-06-01/2026-06-02"].kind, sf.SESSION)
        self.assertEqual(kinds["Deploy_2026-06-01/2026-06-02"].deployment, "Deploy_2026-06-01")

    def test_aquabugs_organising_folder(self):
        kinds = sf.classify_folders(["frijoles_1/Aquabugs_AB25_prizeViper_2026-11-07/prizeViper_2026-11-07"])
        k = kinds["frijoles_1/Aquabugs_AB25_prizeViper_2026-11-07/prizeViper_2026-11-07"]
        self.assertEqual(k.kind, sf.SESSION)
        self.assertEqual(k.deployment, "frijoles_1/Aquabugs_AB25_prizeViper_2026-11-07")

    def test_undated_folders_are_left_out_unless_marked(self):
        self.assertEqual(kinds_of(["CIID/CIID_FenceYard"]), {"CIID/CIID_FenceYard": sf.UNDATED})
        marks = sf.Marks({"CIID/CIID_FenceYard"}, set(), True)
        k = sf.classify_folders(["CIID/CIID_FenceYard"], marks)["CIID/CIID_FenceYard"]
        self.assertEqual(k.kind, sf.MARKED_SESSION)
        self.assertEqual(k.deployment, "CIID")

    def test_marked_folder_leaves_its_sub_folders_out(self):
        marks = sf.Marks({"AMI/G1"}, set(), True)
        self.assertEqual(kinds_of(["AMI/G1", "AMI/G1/thumbs", "AMI/G1/x_2026-01-01"], marks), {
            "AMI/G1": sf.MARKED_SESSION,
            "AMI/G1/thumbs": sf.INSIDE_SESSION,
            "AMI/G1/x_2026-01-01": sf.INSIDE_SESSION,
        })

    def test_marking_a_folder_not_a_session_gives_the_session_back_to_its_parent(self):
        rels = ["Cactus/superDorada_2026-08-11", "Cactus/superDorada_2026-08-11/calibration_2026-08-11"]
        self.assertEqual(kinds_of(rels), {
            "Cactus/superDorada_2026-08-11": sf.HOLDS_SESSIONS,
            "Cactus/superDorada_2026-08-11/calibration_2026-08-11": sf.SESSION,
        })
        marks = sf.Marks(set(), {"Cactus/superDorada_2026-08-11/calibration_2026-08-11"}, True)
        self.assertEqual(kinds_of(rels, marks), {
            "Cactus/superDorada_2026-08-11": sf.SESSION,
            "Cactus/superDorada_2026-08-11/calibration_2026-08-11": sf.MARKED_NOT_SESSION,
        })

    def test_marked_session_inside_a_dated_folder_makes_that_folder_its_deployment(self):
        marks = sf.Marks({"Cactus/superDorada_2026-08-11/G1"}, set(), True)
        kinds = sf.classify_folders(["Cactus/superDorada_2026-08-11", "Cactus/superDorada_2026-08-11/G1"], marks)
        self.assertEqual(kinds["Cactus/superDorada_2026-08-11"].kind, sf.HOLDS_SESSIONS)
        self.assertEqual(kinds["Cactus/superDorada_2026-08-11/G1"].deployment, "Cactus/superDorada_2026-08-11")

    def test_folder_inside_a_dated_folder_without_photos_is_inside_it(self):
        kinds = sf.classify_folders(["Deployment_2026-06-01/G1"])
        self.assertEqual(kinds["Deployment_2026-06-01/G1"].kind, sf.INSIDE_SESSION)
        self.assertEqual(kinds["Deployment_2026-06-01/G1"].session, "Deployment_2026-06-01")

    def test_the_project_folder_itself_can_be_a_session(self):
        kinds = sf.classify_folders(["", "reference"], project_name="superDorada_2026-08-11")
        self.assertEqual(kinds[""].kind, sf.SESSION)
        self.assertEqual(kinds["reference"].kind, sf.INSIDE_SESSION)


class OnDisk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="session-folders-test-")
        self.project = os.path.join(self.tmp, "Tucson")
        os.makedirs(self.project)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def photo(self, rel, name="DEV_2026_08_11__22_00_00.jpg"):
        folder = os.path.join(self.project, *rel.split("/")) if rel else self.project
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, name)
        with open(path, "wb") as f:
            f.write(b"jpg")
        return path

    def result(self, rel, name="DEV_2026_08_11__22_00_00_botdetection.json"):
        folder = os.path.join(self.project, "_processed", *rel.split("/"))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, name), "w") as f:
            f.write("{}")

    def test_session_images_take_only_photos_directly_in_session_folders(self):
        keep = [self.photo("Cactus/superDorada_2026-08-11", f"a{i}.jpg") for i in range(3)]
        keep += [self.photo("Cactus/superDorada_2026-08-12", "b.jpg")]
        self.photo("Cactus/superDorada_2026-08-11/reference", "ref.jpg")
        self.photo("Cactus", "map.jpg")
        self.photo("", "site.jpg")
        self.photo("CIID/CIID_FenceYard", "c.jpg")
        self.assertEqual(sf.session_images(self.project, self.project), sorted(keep))
        # A session picked on its own: its photos, not its reference folder's.
        night = os.path.join(self.project, "Cactus", "superDorada_2026-08-11")
        self.assertEqual(sf.session_images(night, self.project), sorted(keep[:3]))
        # A folder inside a session, picked on its own: nothing.
        self.assertEqual(sf.session_images(os.path.join(night, "reference"), self.project), [])

    def test_marks_round_trip_and_mark_removal(self):
        self.photo("CIID/CIID_FenceYard", "c.jpg")
        sf.set_mark(self.project, "CIID/CIID_FenceYard", "session")
        with open(sf.marks_path(self.project)) as f:
            data = json.load(f)
        self.assertEqual(data["format"], "mothbox-session-folders")
        self.assertEqual(data["sessionFolders"], ["CIID/CIID_FenceYard"])
        self.assertEqual(data["notSessionFolders"], [])
        # Writing the first marks file makes the folder a project, as results would.
        self.assertTrue(os.path.isfile(os.path.join(self.project, "mothbox-project.json")))
        self.assertEqual(len(sf.session_images(self.project, self.project)), 1)
        sf.set_mark(self.project, "CIID/CIID_FenceYard", None)
        self.assertEqual(sf.session_images(self.project, self.project), [])

    def test_missing_marks(self):
        self.photo("CIID/CIID_FenceYard", "c.jpg")
        sf.write_marks(self.project, sf.Marks({"CIID/CIID_FenceYard", "Gone/G1"}, {"Old_2026-01-01"}, False))
        self.assertEqual(sf.missing_marks(self.project), [("Gone/G1", "session"), ("Old_2026-01-01", "not_session")])

    def test_first_run_keeps_undated_folders_that_already_have_results(self):
        self.photo("CIID/CIID_FenceYard", "c.jpg")
        self.photo("AMI/G1", "g.jpg")  # photos only: stays out until someone marks it
        self.photo("Cactus/superDorada_2026-08-11", "a.jpg")
        self.result("CIID/CIID_FenceYard")
        rels = ["CIID/CIID_FenceYard", "AMI/G1", "Cactus/superDorada_2026-08-11"]

        # Before the scan writes the file, processed undated folders already count.
        images = sf.session_images(self.project, self.project)
        self.assertEqual(sorted(os.path.basename(p) for p in images), ["a.jpg", "c.jpg"])
        self.assertFalse(os.path.exists(sf.marks_path(self.project)))

        self.assertEqual(sf.first_run_marks(self.project, rels), {"CIID/CIID_FenceYard"})
        self.assertEqual(sf.read_marks(self.project).sessions, {"CIID/CIID_FenceYard"})
        # Once the file exists it is followed as written: unmarking sticks.
        sf.set_mark(self.project, "CIID/CIID_FenceYard", None)
        self.assertEqual(sf.first_run_marks(self.project, rels), set())
        self.assertEqual([os.path.basename(p) for p in sf.session_images(self.project, self.project)], ["a.jpg"])

    def test_classify_project_sees_photo_folders_above_the_scanned_one(self):
        self.photo("Cactus/superDorada_2026-08-11", "a.jpg")
        inner = os.path.dirname(self.photo("Cactus/superDorada_2026-08-11/reference", "r.jpg"))
        kinds = sf.classify_project(self.project, [inner])
        self.assertEqual(list(kinds.values())[0].kind, sf.INSIDE_SESSION)


if __name__ == "__main__":
    unittest.main()
