"""Build aligned identifier text and OOD features from the local UML export."""
import csv
import math
import re
from collections import Counter
from pathlib import Path
from xml.parsers import expat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "UML-Derived OOD-Metrics Defect Graph Dataset"
OUT = ROOT / "data" / "processed"
KEYWORDS = set("""
abstract assert boolean break byte case catch char class const continue default do
double else enum extends final finally float for goto if implements import instanceof
int interface long native new package private protected public return short static
strictfp super switch synchronized this throw throws transient try void volatile while
true false null
""".split())
BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
WORD = re.compile(r"[^\W_]+")


def normalize(name):
    return [w for w in WORD.findall(BOUNDARY.sub(" ", name).lower()) if w not in KEYWORDS]


def extract(path, wanted):
    """Read the UML model only. Keep nested classifiers separate from parents."""
    parser = expat.ParserCreate()
    stack, found = [], {}

    def start(tag, attrs):
        if tag in ("packagedElement", "nestedClassifier"):
            key = attrs.get("xmi:id")
            stack.append(key if key in wanted else None)
            if stack[-1]:
                if key in found:
                    raise ValueError(f"Duplicate XMI classifier {key}")
                found[key] = normalize(attrs["name"])
        elif (stack and stack[-1] and tag in ("ownedAttribute", "ownedOperation", "ownedParameter")
              and attrs.get("direction") != "return"):
            found[stack[-1]].extend(normalize(attrs.get("name", "")))

    class ModelEnd(Exception):
        pass

    def end(tag):
        if tag in ("packagedElement", "nestedClassifier"):
            stack.pop()
        if tag == "uml:Model":
            raise ModelEnd

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        with path.open("rb") as source:
            parser.ParseFile(source)
    except ModelEnd:
        pass
    if wanted - found.keys():
        raise ValueError(f"{path}: {len(wanted - found.keys())} unmatched IDs")
    return found


def read_nodes(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        return reader.fieldnames, list(reader)


def fingerprint(path):
    fields, rows = read_nodes(path)
    return Counter(tuple(r[k] for k in fields if k not in ("ID", "Package")) for r in rows)


def main():
    graph = DATA / "GraphData"
    duplicate = graph / "BugPrediction/lucene-2.4_nodes.csv"
    if fingerprint(duplicate) != fingerprint(graph / "PROMISE/lucene-2.4_nodes.csv"):
        raise ValueError("Lucene exports differ. Review before excluding one.")
    OUT.mkdir(parents=True, exist_ok=True)
    seen, vocab, projects = set(), set(), set()
    counts = Counter()
    metrics = None
    with (OUT/"class_text.csv.tmp").open("w", newline="", encoding="utf8") as a, \
         (OUT/"metrics.csv.tmp").open("w", newline="", encoding="utf8") as b, \
         (OUT/"manifest.csv.tmp").open("w", newline="", encoding="utf8") as c:
        texts, features, manifest = map(csv.writer, (a, b, c))
        texts.writerow(["class_id", "text", "label", "project", "source", "diagram", "type"])
        manifest.writerow(["source", "diagram", "project", "labeled", "positive", "unlabeled", "empty_text"])
        for path in sorted(graph.glob("*/*_nodes.csv")):
            if path == duplicate:
                continue
            source = path.parent.name
            diagram = path.name.removesuffix("_nodes.csv")
            project = re.split(r"-(?=\d)", diagram)[0].lower()
            projects.add(project)
            fields, rows = read_nodes(path)
            if metrics is None:
                metrics = fields[7:-2]
                features.writerow(["class_id", *metrics])
            if fields[7:-2] != metrics or len(metrics) != 66 or fields[-2:] != ["bug", "label"]:
                raise ValueError(f"Unexpected schema in {path}")
            labels = Counter(r["label"] for r in rows)
            if labels.keys() - {"-1", "0", "1"}:
                raise ValueError(f"Unexpected labels in {path}")
            rows = [r for r in rows if r["label"] != "-1"]
            words = extract(DATA/"XMI"/source/(diagram+".xml"), {r["ID"] for r in rows})
            empty = 0
            for row in rows:
                key = row["ID"]
                values = [row[m] for m in metrics]
                if key in seen or not all(math.isfinite(float(v)) for v in values):
                    raise ValueError(f"Invalid row {path} {key}")
                seen.add(key)
                vocab.update(words[key])
                empty += not words[key]
                counts["tokens"] += len(words[key])
                texts.writerow([key, " ".join(words[key]), row["label"], project, source, diagram, row["Type"]])
                features.writerow([key, *values])
                counts[row["Type"]] += 1
            manifest.writerow([source, diagram, project, len(rows), labels["1"], labels["-1"], empty])
            counts.update(labels)
            counts["diagrams"] += 1
            counts["empty"] += empty
    print(counts, len(seen), "rows,", len(projects), "groups,", len(vocab), "unique words")
    if (counts["diagrams"], len(seen), counts["1"]) != (70, 65278, 15824):
        raise ValueError("Totals differ from proposal")
    for name in ("class_text", "metrics", "manifest"):
        (OUT/f"{name}.csv.tmp").replace(OUT/f"{name}.csv")


if __name__ == "__main__":
    main()
