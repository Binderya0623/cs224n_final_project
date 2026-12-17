import csv
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from scripts.prepare import OUT, extract, normalize


class PreparationTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(normalize("getHTTPResponse_userID"), ["get", "http", "response", "user", "id"])
        self.assertEqual(normalize("public_class_Return"), [])

    def test_nested(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"test.xml"
            path.write_text("""<uml:Model xmlns:uml="urn:uml" xmlns:xmi="urn:xmi">
                <packagedElement xmi:id="a" name="Outer">
                    <ownedAttribute name="user_id"/>
                    <nestedClassifier xmi:id="b" name="Inner">
                        <ownedOperation name="getURL">
                            <ownedParameter name="host"/>
                            <ownedParameter direction="return" name="result"/>
                        </ownedOperation>
                    </nestedClassifier>
                    <ownedOperation name="save"/>
                </packagedElement></uml:Model>""")
            self.assertEqual(extract(path, {"a", "b"}), {
                "a": ["outer", "user", "id", "save"], "b": ["inner", "get", "url", "host"]})
            with self.assertRaises(ValueError):
                extract(path, {"missing"})

    def test_generated_tables(self):
        with (OUT/"class_text.csv").open(encoding="utf8") as a, (OUT/"metrics.csv").open() as b:
            rows, metrics = csv.DictReader(a), csv.reader(b)
            header = next(metrics)
            self.assertEqual(len(set(header)), 67)
            self.assertFalse({"label", "bug"} & set(header))
            ids, groups = set(), set()
            positives = 0
            for row, features in zip(rows, metrics, strict=True):
                self.assertEqual(len(features), 67)
                self.assertEqual(row["class_id"], features[0])
                self.assertNotIn(features[0], ids)
                ids.add(features[0])
                groups.add(row["project"])
                self.assertIn(row["label"], ("0", "1"))
                positives += int(row["label"])
            self.assertEqual((len(ids), positives, len(groups)), (65278, 15824, 36))
