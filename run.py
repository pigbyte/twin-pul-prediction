"""Project entry point. No network or package installation."""
from pathlib import Path
import argparse
import os
import subprocess
import shutil
import sys
import datetime
import json

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "PUL-GitHub"
EXT = ROOT / "extension"
IN = ROOT / "inputs"
EXPERIMENTS = {
    "controls":"p0_1_dual_depth_controls", "mechanism":"p0_2_complementarity_mechanism",
    "norm":"p0_3_layernorm_confound","matched":"p0_4_matched_3d_controls",
    "other":"p1_1_cross_plm_validation","enzymes":"p1_2_cross_task_enzymes",
    "overlap":"p1_3_strict97_overlap_audit","history":"p1_3_stratified_generalization"
}
BASIC = ["check","paper","scan","figures","mil","structure","diagnose","dbcan","sequence","review","extra","refit","baselines","stability","twins"]
GROUPS = {"main":["paper","mil","structure","dbcan","baselines","diagnose","sequence","refit","extra","stability","twins"],
          "extended":list(EXPERIMENTS),"all":["main","scan","extended","figures","plots","review"]}


def inspect_release(check_source):
    """Check the public files or list missing external inputs before a replay."""
    import csv
    import hashlib

    sources = scripts = 0
    external = 0
    missing = []
    for base, name in ((ROOT, "manifest.csv"), (REPO, "provenance/repository_sha256.csv")):
        with (base / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                path = (base / row["path"]).resolve()
                if not path.is_relative_to(base):
                    raise SystemExit(f"Invalid path in {name}")
                if row["role"] == "external":
                    external += 1
                    if not check_source and not path.is_file():
                        missing.append(path.relative_to(ROOT).as_posix())
                    continue
                if row["role"] != "source":
                    raise SystemExit(f"Unexpected file role in {name}")
                if check_source:
                    raw = path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                        raise SystemExit(f"Source checksum mismatch for {row['path']}")
                    if path.suffix == ".py":
                        compile(raw, str(path), "exec")
                        scripts += 1
                    elif path.suffix == ".json":
                        json.loads(raw)
                    sources += 1
    if check_source:
        if not scripts or not external:
            raise SystemExit("Incomplete release manifests")
        print(f"Verified {sources} release files and compiled {scripts} Python scripts.")
        print(f"Skipped {external} external files. No experiment was run.")
    elif missing:
        raise SystemExit(
            f"Missing {len(missing)} archived inputs, including {missing[0]}. "
            "This source release excludes study data. See README.md for the input layout "
            "or use 'python -B run.py source' to check the code alone."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps",nargs="+",choices=BASIC+list(EXPERIMENTS)+list(GROUPS)+["plots","source"],
                   help="Use source alone to validate this code release without the study archive.")
    p.add_argument("--out",type=Path,help="Output below this project. Use the same name to add stages.")
    opts = p.parse_args()
    if not __debug__:
        p.error("Disable -O, validation uses assertions.")
    if "source" in opts.steps:
        if opts.steps != ["source"] or opts.out:
            p.error("Run source by itself, without --out.")
        inspect_release(True)
        return
    out = (opts.out or ROOT/"runs"/datetime.datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    if not out.is_relative_to(ROOT/"runs") or out == ROOT/"runs":
        p.error("Use --out runs/name under the project.")
    inspect_release(False)
    from review import manifests
    manifests()
    out.mkdir(exist_ok=True,parents=True)
    env = os.environ.copy()
    env.update(PUL_DATA_ROOT=str(IN),PUL_MIL_OUTPUT=str(out/"mil"),PUL_STRUCTURE_ROOT=str(IN/"structures"),
               PUL_STRUCTURE_OUTPUT=str(out/"structure"),PUL_RUN=str(out/"scratch"),PUL_EXT=str(out/"ext"),
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
               PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",PYTHONIOENCODING="utf-8",
               MPLCONFIGDIR=str(out/"mpl"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    def call(script,*args):
        with (out/(script.stem+".log")).open("w",encoding="utf8") as log:
            print("Running",script.name,"→",log.name,flush=True)
            child = env.copy()
            if script.stem in {EXPERIMENTS[k] for k in ("history","mechanism","norm","matched","other")}:
                for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
                    child[key] = "20"
            result = subprocess.run([sys.executable,"-B",str(script),*map(str,args)],env=child,
                                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            print(Path(log.name).read_text(encoding="utf8",errors="replace")[-1800:])
            raise SystemExit(result.returncode)
        print("OK",script.stem,flush=True)

    def seed_cache():
        source = EXT/"archive"
        for f in source.rglob("*"):
            if f.suffix!=".npz" and f.parent.name!="raw_csv":
                continue
            dest = out/"ext"/f.relative_to(source)
            dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists() and dest.read_bytes()!=f.read_bytes():
                p.error(f"Unexpected cache contents: {dest}. Choose a fresh run.")
            if not dest.exists():
                shutil.copyfile(f,dest)

    steps = []
    def add(name):
        if name in GROUPS:
            for s in GROUPS[name]:
                add(s)
        elif name not in steps:
            steps.append(name)
    for name in opts.steps:
        add(name)
    print(out,flush=True)
    for s in steps:
        if s in ("check","scan","paper","figures"):
            if (out/s).exists():
                p.error(f"Already exists: {out/s}. Choose a fresh run.")
            call(REPO/"run.py",s,"--out",out/s)
            (out/f"run_{s}.log").write_bytes((out/"run.log").read_bytes())
        elif s=="twins":
            call(ROOT/"twin_specificity"/"analyze.py","--out",out/"twins")
        elif s=="mil":
            for name in ["run_audit","verify_results"]:
                call(REPO/"audits/mil_conformal"/(name+".py"))
        elif s=="structure":
            if not (out/"mil/audit_checks.json").exists():
                p.error("Run mil in the same output first")
            shutil.copytree(IN/"structural_cache",out/"structure",dirs_exist_ok=True)
            for name in ["structure_and_align","score_probes","audit_twin_labels","verify_audit"]:
                call(REPO/"audits/structural"/(name+".py"))
        elif s in EXPERIMENTS:
            seed_cache()
            call(EXT/(EXPERIMENTS[s]+".py"))
        elif s=="plots":
            for script in sorted(EXT.glob("make*.py")):
                call(script)
        else:
            call(ROOT/(s+".py"),out)
    print("Done",steps,flush=True)


if __name__=="__main__":
    main()
