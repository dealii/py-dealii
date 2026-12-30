"""Generate the offline inventory from pinned deal.II and Code Gallery revisions."""

import argparse
import difflib
from html import unescape
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile
from urllib.request import urlretrieve


DIRECTORY = Path(__file__).resolve().parent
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
            if re.fullmatch(r"doc/(?:entry-name|author|builds-on|kind|tooltip|dependencies|intro\.dox)", relative_path):
                record[relative_path] = archive.extractfile(member).read().decode("utf-8").strip()
            elif relative_path.endswith((".cc", ".cpp", ".cxx", ".h", ".hpp")):
                if relative_path.endswith((".cc", ".cpp", ".cxx")):
                    record["program"] = True
                    if relative_path == f"{identifier}.cc":
                        record["original_program"] = relative_path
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


def make_entry(identifier, record, pins, gallery_pages):
    description = first_line(record["doc/tooltip"])
    intro = record.get("doc/intro.dox", "")
    citation = re.search(r"@dealiiTutorialDOI\{([^,}]+),", intro)
    step = STEP.fullmatch(identifier)
    if step:
        collection = "tutorial"
        repo = "dealii"
        revision = pins["tutorial_revision"]
        source_path = f"examples/{identifier}"
        documentation = f"step_{step[1]}.html"
        title = description
        slug = identifier
        kind = first_line(record["doc/kind"])
        topic = TOPICS[kind]
        authors = tutorial_authors(identifier, intro)
    else:
        collection = "gallery"
        repo = "code-gallery"
        revision = pins["gallery_revision"]
        source_path = identifier
        documentation = f"code_gallery_{identifier.replace('-', '_')}.html"
        title = first_line(record["doc/entry-name"])
        kind = first_line(record.get("doc/kind", "")) or "code-gallery"
        slug = identifier.lower().replace("_", "-")
        topic = TOPICS.get(kind) or next((name for name, ids in GALLERY_TOPICS.items() if identifier in ids),
                                         "Numerical techniques")
        authors = [name.split("<", 1)[0].strip() for name in record["doc/author"].splitlines() if name.strip()]
    if not title or not description:
        raise ValueError(f"{identifier}: missing title or tooltip")

    docs = f"https://dealii.org/{pins['documentation_version']}/doxygen/deal.II/"
    repo_url = f"https://github.com/dealii/{repo}"
    upstream = {
        "revision": revision,
        "documentation": docs + documentation,
        "source": f"{repo_url}/tree/{revision}/{source_path}",
        "commit": pins["tutorial_commit"] if step else revision,
        "authors": authors,
        "license": f"{repo_url}/blob/{revision}/LICENSE.md",
        "licenses": sorted({license.strip() for license in record["licenses"]}),
        "requirements": list(dict.fromkeys(record.get("doc/dependencies", "").split())),
    }
    if citation:
        upstream["citation"] = "https://doi.org/" + citation[1]
    if identifier == "step-53":
        upstream["data_credit"] = "D. Sarah Stamps provided the data for the original tutorial."
    if step:
        upstream["program"] = f"{repo_url}/blob/{upstream['commit']}/{source_path}/{record['original_program']}"
    prerequisites = [gallery_pages.get(link, link) for link in first_line(record["doc/builds-on"]).split()]
    return {
        "collection": collection,
        "id": identifier,
        "title": title,
        "slug": slug,
        "topic": topic,
        "kind": kind,
        "description": description,
        "upstream": upstream,
        "prerequisites": prerequisites,
    }


def first_line(value):
    return next(iter(value.splitlines()), "").strip()


def refresh(pins, tutorial_archive, gallery_archive):
    tutorials = inventory(tutorial_archive, "dealii-" + pins["tutorial_commit"], True)
    gallery = inventory(gallery_archive, "code-gallery-" + pins["gallery_revision"], False)
    gallery_pages = {"code_gallery_" + identifier.replace("-", "_"): identifier for identifier in gallery}
    entries = [
        make_entry(identifier, records[identifier], pins, gallery_pages)
        for records, identifiers in (
            (tutorials, sorted(tutorials, key=lambda identifier: int(STEP.fullmatch(identifier)[1]))),
            (gallery, sorted(gallery, key=str.casefold)),
        )
        for identifier in identifiers
    ]
    identifiers = {entry["id"] for entry in entries}
    for entry in entries:
        unknown = set(entry["prerequisites"]) - identifiers
        if unknown:
            raise ValueError(f"{entry['id']}: unknown upstream reading links {sorted(unknown)}")
    return {"schema_version": 1, "pins": pins, "entries": entries}


def download(pins, directory):
    tutorial_repository = "https://github.com/dealii/dealii.git"
    revision = pins["tutorial_revision"]
    if not re.fullmatch(r"v[0-9]+(?:\.[0-9]+)+", revision):
        raise ValueError(f"Expected a pinned deal.II release tag, got {revision!r}")
    rows = subprocess.check_output(
        ["git", "ls-remote", "--tags", tutorial_repository, f"refs/tags/{revision}",
         f"refs/tags/{revision}^{{}}"], text=True
    )
    refs = {ref: commit for commit, ref in map(str.split, rows.splitlines())}
    tag = f"refs/tags/{revision}"
    if refs.get(tag + "^{}", refs.get(tag)) != pins["tutorial_commit"]:
        raise ValueError(f"{revision} does not resolve to the pinned tutorial commit")
    paths = []
    for project, commit in (("dealii", pins["tutorial_commit"]), ("code-gallery", pins["gallery_revision"])):
        if not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError(f"Expected a full commit SHA for {project}")
        path = directory / f"{project}.tar.gz"
        urlretrieve(f"https://codeload.github.com/dealii/{project}/tar.gz/{commit}", path)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tutorial-archive", type=Path)
    parser.add_argument("--gallery-archive", type=Path)
    parser.add_argument("--write", action="store_true", help="write the generated inventory")
    parser.add_argument("--verify-upstream", action="store_true", help="regenerate from GitHub by commit")
    args = parser.parse_args()
    if bool(args.tutorial_archive) != bool(args.gallery_archive):
        parser.error("provide both archives for offline regeneration")
    file = DIRECTORY / "catalog.json"
    before = file.read_text(encoding="utf-8") if file.exists() else ""
    pins = json.loads((DIRECTORY / "upstream.json").read_bytes())
    if (args.write and not args.tutorial_archive and not args.verify_upstream
            and json.loads(before or "{}").get("pins") == pins):
        return 0
    try:
        with tempfile.TemporaryDirectory() as work:
            archives = ((args.tutorial_archive, args.gallery_archive) if args.tutorial_archive
                        else download(pins, Path(work)))
            data = refresh(pins, *archives)
    except (ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    after = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.write:
        if before != after:
            file.write_text(after, encoding="utf-8")
    elif before != after:
        print("".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                         fromfile="catalog.json", tofile="refreshed catalog.json")), end="")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
