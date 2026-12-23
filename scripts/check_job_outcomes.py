"""What happened to the jobs a session submitted, read back from Slurm.

A session that submits long runs and then ends leaves nobody watching them. Four
compounds BERT runs died on a Friday evening and were not noticed until Monday --
56 hours with nothing of that workstream running -- because the only watcher was a
background shell inside the session that submitted them.

Two things are needed and this covers the second: the first is that Slurm itself
records a bad ending (`workflows/on-job-failure.sbatch`), and the second is that a
later session can ask "what did I submit, and how did it end" without having to
remember. Job ids come from a submission record on disk, so the question survives
the session that asked it.

TIMEOUT is not a failure here. A segment cut by the wall clock is the ordinary end of
a chained run and the next segment continues from its checkpoint; the states worth
acting on are FAILED, NODE_FAIL, CANCELLED and OUT_OF_MEMORY.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import subprocess

ACTIONABLE = {"FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE"}
BENIGN = {"COMPLETED", "RUNNING", "PENDING", "COMPLETING", "TIMEOUT"}

#: A spare segment that follows a finished run ends FAILED with exit 1, because the
#: launcher refuses it. That is the spare doing its job, not a run that broke, and the
#: molnl batch grid put 60 such rows in front of whatever actually went wrong.
#:
#: There are three refusals and all three have to be here. bert-grid.sbatch checks the
#: step count first ("the run already reached step N of N, so there is nothing for this
#: segment to do"), the previous segment's state second ("it finished the run, so
#: there is nothing to continue"), and whether segments.log names the job that ran the
#: previous segment third ("cannot tell which job ran segment N"). The first version of
#: this list held only the second sentence, so the daily check reported 60 jobs to act
#: on for three days running and every one of them was a spare; the third was added on
#: 2026-12-09, when the compounds grid had six of them.
#:
#: The third one is benign because of how the spares are queued. Segments 2..n of an
#: arm go into the queue together with segment 1. When segment 1 finishes the run
#: inside its own wall clock, segment 2 refuses with the second sentence and writes no
#: row to segments.log -- so segment 3 finds no row for segment 2 and refuses with the
#: third. It is the same spare chain one link further along.
#:
#: Deliberately absent, and they stay absent: the refusals that say a submission was
#: wrong rather than unnecessary. A config whose lr_scheduler_type does not allow
#: EXTEND=1, a SEGMENT=1 pointed at an output that already holds checkpoints, a
#: continuation with no checkpoint to continue from, and a previous segment that ended
#: anything other than COMPLETED or TIMEOUT -- CANCELLED, after the 2026-10-21 stop,
#: is the case this list must never swallow. In each the run somebody asked for did
#: not happen.
SPARE_SEGMENT = (
    "so there is nothing for this segment to do",
    "it finished the run, so there is nothing to continue",
    "cannot tell which job ran segment",
)


def refused_as_a_spare(job_id, log_dirs):
    """True when this job's log holds one of the launcher's refusal sentences."""
    for directory in log_dirs:
        for path in glob.glob(os.path.join(directory, f"*-{job_id}.out")):
            try:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    text = handle.read()
            except OSError:
                continue
            if any(sentence in text for sentence in SPARE_SEGMENT):
                return True
    return False


def sacct(job_ids):
    """State, name and elapsed for each id, as Slurm reports it."""
    if not job_ids:
        return {}
    out = subprocess.run(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(job_ids),
         "-o", "JobID,JobName,State,Elapsed,End"],
        capture_output=True, text=True, timeout=120).stdout
    rows = {}
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 5:
            continue
        jid = parts[0].split(".")[0]
        rows.setdefault(jid, {"job_id": jid, "name": parts[1],
                              "state": parts[2].split()[0] if parts[2] else "",
                              "elapsed": parts[3], "end": parts[4]})
    return rows


def read_record(path):
    """Job ids from a submission record.

    The old form is one `job_id<TAB>label` per line. Newer submitters write a TSV
    with a header, where the id is a `job_id` column and not the first one -- the
    first is when it was submitted. Both are read here, because asking a later
    session to remember which shape a record has defeats the point of the record.
    """
    ids = []
    if not os.path.exists(path):
        return ids
    column = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if not ids and "job_id" in parts and not parts[0].isdigit():
                column = parts.index("job_id")   # a header line
                continue
            if column < len(parts) and parts[column].strip().isdigit():
                ids.append(parts[column].strip())
    return ids


def read_handled(path):
    """{job id: why} from a `job_id<TAB>why` TSV, header optional.

    A job named here is one somebody has already answered for -- resubmitted,
    superseded, or known to be a spare. It is still reported, with the reason, but
    away from the jobs that need an answer, so the count at the top of the report
    means what it says.
    """
    handled = {}
    if not path or not os.path.exists(path):
        return handled
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if not parts[0].strip().isdigit():
                continue          # a header, or a line that names no job
            handled[parts[0].strip()] = parts[1].strip() if len(parts) > 1 else "(no reason given)"
    return handled


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", action="append", default=[],
                    help="a submission record; repeat for several")
    ap.add_argument("--job", action="append", default=[], help="a job id; repeat")
    ap.add_argument("--handled",
                    help="a TSV of job ids already dealt with: `job_id<TAB>why`."
                         " They are reported as handled, with the reason, instead of"
                         " being counted among the ones that need action. Without"
                         " this, a job that was resubmitted days ago keeps heading"
                         " the list every morning, and a real failure arriving later"
                         " joins the bottom of it: the molnl grid lost three days"
                         " that way, with two genuine failures sitting inside a"
                         " standing list of sixty")
    ap.add_argument("--out", help="TSV to write")
    ap.add_argument("--logs", action="append", default=[],
                    help="a directory of slurm logs; a FAILED job whose log holds the "
                         "continuation guard's refusal is counted as a spare segment "
                         "rather than something to act on. Repeat for several")
    args = ap.parse_args(argv)

    ids = list(args.job)
    for r in args.record:
        ids.extend(read_record(r))
    ids = sorted(set(ids), key=lambda x: (len(x), x))
    if not ids:
        print("  no job id; pass --record or --job")
        return 2

    rows = sacct(ids)
    missing = [i for i in ids if i not in rows]
    # Two ways a FAILED row needs no action, and they answer different questions.
    # --logs recognises a spare segment from the launcher's own refusal, which is the
    # job doing what it was queued to do. --handled names a job a person has already
    # answered for -- resubmitted, superseded -- and carries their reason. A row can
    # be both; it is taken out once, as a spare, because that is the stronger
    # statement: nothing ever needed doing about it.
    actionable = [r for r in rows.values() if r["state"] in ACTIONABLE]
    spares = []
    if args.logs:
        spares = [r for r in actionable if refused_as_a_spare(r["job_id"], args.logs)]
        spare_ids = {r["job_id"] for r in spares}
        actionable = [r for r in actionable if r["job_id"] not in spare_ids]
    handled = read_handled(args.handled) if args.handled else {}
    unknown = [r for r in rows.values() if r["state"] not in BENIGN | ACTIONABLE]
    # --handled has to cover both lists, and for CANCELLED it is the second one that
    # matters. CANCELLED is in neither ACTIONABLE nor BENIGN, so a cancelled job is
    # reported under "the state is not known" rather than among the jobs to act on.
    # The set-aside was drawn from `actionable` alone, so naming a cancelled job in
    # the handled file did nothing: the three compounds xl segments cancelled on
    # 2026-12-14 and resubmitted were listed there and still printed as unknown. A
    # job somebody has already answered for is answered for whichever of the two
    # lists it would otherwise appear in.
    set_aside = [r for r in actionable + unknown if r["job_id"] in handled]
    actionable = [r for r in actionable if r["job_id"] not in handled]
    unknown = [r for r in unknown if r["job_id"] not in handled]

    print(f"  asked about {len(ids)}; Slurm answered for {len(rows)}")
    for label, group in (("needs action", actionable), ("state not known", unknown)):
        if group:
            print(f"\n  {label}: {len(group)}")
            for r in sorted(group, key=lambda x: x["job_id"]):
                print(f"    {r['job_id']:>10s} {r['name'][:38]:38s} {r['state']:14s} "
                      f"{r['elapsed']:>11s} {r['end']}")
    if set_aside:
        print(f"\n  already answered for: {len(set_aside)}")
        for r in sorted(set_aside, key=lambda x: x["job_id"]):
            print(f"    {r['job_id']:>10s} {r['name'][:38]:38s} {r['state']:14s} "
                  f"{handled[r['job_id']]}")
    if spares:
        print(f"\n  the continuation guard refused a spare segment: {len(spares)}"
              " (nothing to do)")
        print("    the run finished / the previous segment finished it / "
              "segments.log does not name the previous segment's job")
    if missing:
        print(f"\n  no record in Slurm (too old): {len(missing)} {missing[:8]}")
    if not actionable and not unknown:
        print("\n  nothing needs action")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["job_id", "name", "state", "elapsed", "end"],
                               delimiter="\t")
            w.writeheader()
            w.writerows(sorted(rows.values(), key=lambda r: r["job_id"]))
        print(f"\n  {args.out}")
    return 1 if actionable else 0


if __name__ == "__main__":
    raise SystemExit(main())
