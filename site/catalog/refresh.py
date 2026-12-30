"""Compare the checked-in catalog with pinned upstream sources and indices."""

import argparse
import difflib
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


DIRECTORY = Path(__file__).resolve().parent
PINS = json.loads((DIRECTORY / "upstream.json").read_text())
DOCS = f"https://dealii.org/{PINS['documentation_version']}/doxygen/deal.II/"
STEP = re.compile(r"step-([1-9][0-9]*)")
TOPICS = {
    "basic": "Getting started",
    "techniques": "Numerical techniques",
    "time dependent": "Time-dependent problems",
    "solids": "Solid mechanics",
    "fluids": "Fluid mechanics",
}
GALLERY_TOPICS = {
    "Solid mechanics": {
        "ALE_Finite_Strain_Plasticity", "CeresFE", "ElastoplasticTorsion",
        "Linear_Elastic_Active_Skeletal_Muscle_Model", "Nonlinear_PoroViscoelasticity",
        "Phase_field_fracture_model_in_3D", "Quasi_static_Finite_strain_Compressible_Elasticity",
        "Quasi_static_Finite_strain_Quasi_incompressible_ViscoElasticity", "goal_oriented_elastoplasticity",
    },
    "Fluid mechanics": {
        "MLMC_random_darcy_flow", "NavierStokes_TRBDF2_DG", "parallel_flow_routing",
        "time_dependent_navier_stokes", "two_phase_flow",
    },
    "Time-dependent problems": {
        "Crystal_Growth_Phase_Field_Model", "Distributed_Moving_Laser_Heating", "Heat_Eqn_Parallel",
        "Swift-Hohenberg-Solver", "TravelingWaves", "nonlinear-heat_transfer_with_AD_NOX", "parallel_in_time",
    },
}
TRACKER_ROW = re.compile(
    r"^- \[[ xX]\] \[(?P<title>.+?)\]\((?P<docs>https://dealii.org/[^)]+)\)"
    r" · \[source\]\((?P<source>https://github.com/dealii/[^)]+)\)"
    r"(?: \*\*(?P<step_title>.+?)\*\*)? \((?P<links>[^)]*)\) —"
)


class Index(HTMLParser):
    def __init__(self, filename, page_pattern):
        super().__init__()
        self.pages = set()
        self.page_pattern = page_pattern
        self.feed(filename.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            if href and re.fullmatch(self.page_pattern, href):
                self.pages.add(href)


def require_inventory(label, expected, actual):
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(f"{label}. Missing {missing}. Unexpected {unexpected}.")


def tracker_rows(filename):
    rows = {}
    for line in filename.read_text(encoding="utf-8").splitlines():
        match = TRACKER_ROW.match(line)
        if match:
            row = match.groupdict()
            identifier = row["source"].rsplit("/", 1)[-1]
            if identifier in rows:
                raise ValueError(f"Duplicate tracker entry {identifier}")
            links = row["links"]
            row["links"] = [] if links == "independent" else links.split(", ")
            rows[identifier] = row
    return rows


def inventory(filename, prefix, tutorial):
    records = {}
    with tarfile.open(filename, "r|*") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if parts[0] != prefix:
                raise ValueError(f"Expected archive root {prefix}, got {parts[0]}")
            if not member.isfile():
                continue
            if tutorial:
                if len(parts) < 4 or parts[1] != "examples" or not STEP.fullmatch(parts[2]):
                    continue
                identifier, *relative = parts[2:]
            else:
                if len(parts) < 3 or parts[1].startswith("."):
                    continue
                identifier, *relative = parts[1:]
            relative_path = "/".join(relative)
            record = records.setdefault(identifier, {"licenses": set()})
            if re.fullmatch(r"doc/(?:entry-name|author|builds-on|kind|dependencies|intro\.dox)", relative_path):
                record[relative_path] = archive.extractfile(member).read().decode("utf-8").strip()
            elif relative_path.endswith((".cc", ".cpp", ".cxx", ".h", ".hpp")):
                if relative_path.endswith((".cc", ".cpp", ".cxx")):
                    record["program"] = True
                header = archive.extractfile(member).read(4096).decode("utf-8", errors="replace")
                record["licenses"].update(re.findall(r"SPDX-License-Identifier: ([^\r\n*]+)", header))
    if not tutorial:
        # This directory contains a book README and no runnable program.
        book = records.pop("Magneto_Active_Polymers_Book", {})
        if book.get("program") or "doc/entry-name" in book:
            raise ValueError("Reassess the Code Gallery book exclusion")
    for identifier, record in records.items():
        if not record.get("program"):
            raise ValueError(f"{identifier} has no C++ source in {filename}")
    return records


def tutorial_authors(identifier, intro):
    # These introductions use different attribution wording or include affiliations in the sentence.
    special = {
        "step-15": ["Sven Wetterauer"],
        "step-33": ["David Neckels"],
        "step-35": ["Abner Salgado"],
        "step-38": ["Andrea Bonito", "M. Sebastian Pauletti", "Wolfgang Bangerth"],
        "step-41": ["Jörg Frohne"],
        "step-42": ["Jörg Frohne", "Timo Heister", "Wolfgang Bangerth"],
        "step-49": ["Timo Heister", "Yuhan Zhou", "Wolfgang Bangerth", "David Wells", "Sean Ingimarson"],
        "step-53": ["Wolfgang Bangerth", "Luca Heltai"],
        "step-58": ["Wolfgang Bangerth", "Yong-Yong Cai"],
        "step-60": ["Luca Heltai", "Giovanni Alzetta"],
        "step-64": ["Bruno Turcksin", "Daniel Arndt"],
        "step-77": ["Wolfgang Bangerth"],
        "step-90": ["Vladimir Yushutin", "Timo Heister"],
        "step-97": ["Siarhei Uzunbajakau"],
        "step-98": ["Siarhei Uzunbajakau"],
        "step-104": ["Quang Hoang", "Timo Heister"],
    }
    if identifier in special:
        return special[identifier]
    block = re.match(r"<i>(.*?)</i>", intro, re.S)
    first = " ".join(block[1].split()) if block else ""
    first = re.sub(r"\([^)]*\)", "", first).replace(" at Texas A&amp;M University", "")
    match = re.match(r"This program was contributed by (.+?)(?:(?<!\b[A-Z])\.(?=\s|$)|$)", first)
    if not match:
        return ["the deal.II authors"]
    return [unescape(name.strip()) for name in re.split(r",?\s+and\s+|,", match[1]) if name.strip()]


def make_entry(identifier, record, row, existing, gallery_titles, gallery_pages):
    step = STEP.fullmatch(identifier)
    if step:
        collection = "tutorial"
        repo = "dealii"
        revision = PINS["tutorial_revision"]
        source_path = f"examples/{identifier}"
        documentation = f"step_{step[1]}.html"
        title = row["step_title"]
        slug = identifier
        topic = TOPICS[record["doc/kind"]]
        intro = record.get("doc/intro.dox", "")
        authors = tutorial_authors(identifier, intro)
        citation = re.search(r"@dealiiTutorialDOI\{([^,}]+),", intro)
    else:
        collection = "gallery"
        repo = "code-gallery"
        revision = PINS["gallery_revision"]
        source_path = identifier
        documentation = f"code_gallery_{identifier.replace('-', '_')}.html"
        title = record["doc/entry-name"]
        slug = identifier.lower().replace("_", "-")
        topic = next((name for name, ids in GALLERY_TOPICS.items() if identifier in ids), "Numerical techniques")
        authors = [name.split("<", 1)[0].strip() for name in record["doc/author"].splitlines() if name.strip()]
        citation = None
    if not title or (title != row["title"] and not step):
        raise ValueError(f"{identifier}: tracker title does not match the pinned project")

    repo_url = f"https://github.com/dealii/{repo}"
    upstream = {
        "revision": revision,
        "documentation": DOCS + documentation,
        "source": f"{repo_url}/tree/{revision}/{source_path}",
        "authors": authors,
        "license": f"{repo_url}/blob/{revision}/LICENSE.md",
        "licenses": sorted({license.strip() for license in record["licenses"]}),
        "requirements": list(dict.fromkeys(record.get("doc/dependencies", "").split())),
    }
    if citation:
        upstream["citation"] = "https://doi.org/" + citation[1]
    if identifier == "step-53":
        upstream["data_credit"] = "D. Sarah Stamps provided the data for the original tutorial."
    if upstream["documentation"] != row["docs"] or upstream["source"] != row["source"]:
        raise ValueError(f"{identifier}: original URL differs from the tracker")

    prerequisites = [gallery_pages.get(link, link) for link in record.get("doc/builds-on", "").split()]
    declared = [gallery_titles.get(link, link) for link in row["links"]]
    if prerequisites != declared:
        raise ValueError(f"{identifier}: tracker reading links {declared} differ from pinned {prerequisites}")
    return {
        "collection": collection,
        "id": identifier,
        "title": title,
        "slug": existing.get("slug", slug),
        "topic": existing.get("topic", topic),
        "upstream": upstream,
        "prerequisites": prerequisites,
        "status": existing.get("status", "planned"),
        "python": existing.get("python"),
        "inputs": existing.get("inputs", []),
        "run_profile": existing.get("run_profile"),
        "expected_outputs": existing.get("expected_outputs", []),
        "page": existing.get("page"),
        "assets": existing.get("assets", []),
    }


def refresh(args, previous):
    tutorials = inventory(args.tutorial_archive, "dealii-" + PINS["tutorial_revision"].removeprefix("v"), True)
    gallery = inventory(args.gallery_archive, "code-gallery-" + PINS["gallery_revision"], False)
    gallery_titles = {record["doc/entry-name"]: identifier for identifier, record in gallery.items()}
    gallery_pages = {"code_gallery_" + identifier.replace("-", "_"): identifier for identifier in gallery}
    tracker = tracker_rows(args.tracker)
    require_inventory("tracker", set(tutorials) | set(gallery), set(tracker))
    require_inventory("tutorial index", {identifier.replace("-", "_") + ".html" for identifier in tutorials},
                      Index(args.tutorial_index, r"step_\d+\.html").pages)
    require_inventory("Code Gallery index", {page + ".html" for page in gallery_pages},
                      Index(args.gallery_index, r"code_gallery_\w+\.html").pages)
    old = {entry["id"]: entry for entry in previous["entries"]}
    entries = [
        make_entry(identifier, records[identifier], tracker[identifier], old.get(identifier, {}),
                   gallery_titles, gallery_pages)
        for records, identifiers in (
            (tutorials, sorted(tutorials, key=lambda identifier: int(STEP.fullmatch(identifier)[1]))),
            (gallery, sorted(gallery, key=str.casefold)),
        )
        for identifier in identifiers
    ]
    removed = [identifier for identifier, entry in old.items()
               if identifier not in tracker and (entry["status"] != "planned" or entry["python"] is not None)]
    if removed and args.write:
        raise ValueError(f"Review implemented or in-progress sources before removing {removed}")
    return {"schema_version": 1, "entries": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tracker", "tutorial-archive", "gallery-archive", "tutorial-index", "gallery-index"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="write the refreshed catalog instead of showing the diff")
    args = parser.parse_args()
    file = DIRECTORY / "catalog.json"
    before = file.read_text(encoding="utf-8") if file.exists() else ""
    try:
        data = refresh(args, json.loads(before) if before else {"entries": []})
    except (ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    after = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.write:
        file.write_text(after, encoding="utf-8")
    elif before != after:
        print("".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                         fromfile="catalog.json", tofile="refreshed catalog.json")), end="")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
