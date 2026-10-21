"""Audit and optionally zip an explicit developer handoff; never stage, commit or publish."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile
from release_policy import candidates,candidate

ROOT=Path(__file__).resolve().parents[1]


def sha(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main()->None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--zip",action="store_true",help="Create a local source handoff, never a data archive or remote upload")
    args=p.parse_args()
    out=(ROOT/args.output).resolve()
    if not out.is_relative_to(ROOT) or out==ROOT:p.error("Audit output must stay within workspace")
    out.mkdir(parents=True,exist_ok=False)
    selected=candidates(ROOT)
    rows=[];issues=[];reviewed=[]
    patterns={"private_key":r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
              "credential_token":r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-[A-Za-z0-9_-]{32,}|AKIA[A-Z0-9]{16})",
              "credential_assignment":r'''(?i)(?:api[_-]?key|access[_-]?token|password|client[_-]?secret)\s*[:=]\s*['"]([^'"]{8,})['"]''',
              "personal_path":r"(?i)(?:[A-Z]:[/\\](?:Users|Year[0-9])[/\\]|/home/[^/\s]+/)"}
    for file in selected:
        rel=file.relative_to(ROOT).as_posix()
        size=file.stat().st_size
        rows.append({"path":rel,"bytes":size,"sha256":sha(file),"category":"source/config/tests/docs/CI; explicitly selected"})
        if size>5*1024**2:issues.append({"path":rel,"reason":"candidate over 5 MiB requires review"})
        if file.suffix.lower() in (".py",".md",".json",".yml",".yaml",".toml",".lock",".in") or file.name==".gitignore":
            text=file.read_text(encoding="utf-8-sig")
            for name,pattern in patterns.items():
                for match in re.finditer(pattern,text):
                    line=text[:match.start()].count("\n")+1
                    # The scanner's literal signatures are checks, not credentials.
                    if rel=="scripts/audit_release.py":
                        reviewed.append({"path":rel,"line":line,"reason":"scanner definition"})
                    else:issues.append({"path":rel,"line":line,"reason":name})
    git_check=None
    if (ROOT/".git").is_dir():
        command=subprocess.run(["git","ls-files","--cached","--others","--exclude-standard"],cwd=ROOT,capture_output=True,text=True,check=True)
        visible=set(command.stdout.splitlines())
        expected={r["path"] for r in rows}
        git_check={"unexpected":sorted(visible-expected),"missing":sorted(expected-visible)}
        if git_check["unexpected"] or git_check["missing"]:issues.append({"reason":"gitignore does not match release policy","details":git_check})
        remotes=subprocess.run(["git","remote","-v"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    else:remotes=None
    result={"passed":not issues,"candidate_files":len(rows),"candidate_bytes":sum(r["bytes"] for r in rows),"files":rows,
            "issues":issues,"reviewed_false_positives":reviewed,"git_policy_match":git_check,"remote_configured":bool(remotes),
            "exclusions":["raw data and incomplete downloads","all outputs/cache/video","old package and experimental source","local configs",
                          "personal AGENTS/environment context","venv/build/bytecode/egg-info","historical workspace reports"],
            "limitations":"Pattern scan and explicit candidate review do not establish legal ownership or prove absence of every secret.",
            "release_blockers":["Project-wide software licence not selected","Contributor and university/supervisor publication authority not confirmed"],
            "no_publish_no_commit_no_stage":True}
    (out/"audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (out/"candidate_files.txt").write_text("\n".join(r["path"] for r in rows)+"\n",encoding="utf-8")
    if issues:
        print(json.dumps({"passed":False,"issues":issues},indent=2));raise SystemExit(1)
    if args.zip:
        with zipfile.ZipFile(out/"ulmvis-developer.zip","x",compression=zipfile.ZIP_DEFLATED) as archive:
            for file in selected:archive.write(file,file.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(out/"ulmvis-developer.zip") as archive:
            assert set(archive.namelist())=={r["path"] for r in rows}
            assert archive.testzip() is None
        result["developer_zip_sha256"]=sha(out/"ulmvis-developer.zip")
        (out/"archive_verification.json").write_text(json.dumps({"files":len(rows),"crc_verified":True,"sha256":result["developer_zip_sha256"]},indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("files",)},indent=2))


if __name__=="__main__":main()
