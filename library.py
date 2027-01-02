"""Library state, bulk queue, and commit / skip / undo for staged splits.

State lives in staging/state.json, keyed by song folder path:
  pending    found by a scan, waiting to be split
  split      staged and waiting for review (resplit: a committed song split again, see resplit)
  failed     splitting raised an error (see "error")
  committed  stems written into the song folder (song.<ext> backed up as song.<ext>.orig)
  skipped    reviewed and rejected; song folder untouched
  stems      opened on its own (see inspect_folder): it came with its own stems, including a
             vocals.ogg, so its vocals can be charted here and its backing vocals moved

Committing writes stemsplit-commit.json into the song folder listing the files it added,
so undo removes exactly those and restores the original song audio from the backup.
Songs may start as song.ogg, .opus, .mp3 or .wav; the new tracks are always .ogg.
"""

import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import rbcon as con
import sngfile
import stemsplit

RECORD_NAME = "stemsplit-commit.json"
TMP_SUFFIX = ".stemsplit-tmp"


def state_path(staging):
    return Path(staging) / "state.json"


@contextlib.contextmanager
def _lock(staging, timeout=30):
    """Cross-process lock so the queue and the review server can both update state."""
    lock = Path(staging) / "state.lock"
    deadline = time.time() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > 60:  # left behind by a crashed process
                    lock.unlink()
                    continue
            if time.time() > deadline:
                raise TimeoutError(f"state is locked: {lock}")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        with contextlib.suppress(OSError):
            lock.unlink()


def load_state(staging):
    try:
        return json.loads(state_path(staging).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"songs": {}}


def _save_state(staging, state):
    path = state_path(staging)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def edit_state(staging):
    """Load, let the caller modify, and atomically save the state under the lock."""
    Path(staging).mkdir(parents=True, exist_ok=True)
    with _lock(staging):
        state = load_state(staging)
        yield state
        _save_state(staging, state)


def _now():
    return datetime.now().isoformat(timespec="seconds")


def set_song(state, source, **fields):
    entry = state["songs"].setdefault(str(source), {"name": Path(source).name})
    entry.update(fields, updated=_now())
    return entry


def staged_folders(staging, source=None, kinds=("split",)):
    """{folder name: manifest} for staged splits (or other kinds, e.g. "vocals"), optionally for one song."""
    out = {}
    for m in sorted(Path(staging).glob("*/manifest.json")):
        data = stemsplit.read_manifest(m.parent)
        if data and data.get("kind") in kinds and (source is None or data.get("source") == str(source)):
            out[m.parent.name] = data
    return out


def sync_staged(staging):
    """Adopt staged splits that the state file doesn't know about (e.g. made with `split`)."""
    with edit_state(staging) as state:
        for folder, m in staged_folders(staging).items():
            if m.get("variant_of"):
                continue
            entry = state["songs"].get(m["source"])
            if entry is None or entry.get("status") in ("pending", "failed"):
                set_song(state, m["source"], status="split", staged=folder, flags=m.get("flags", []))


# Files that are never CON packages, so scans don't open them.
NOT_CON_EXTS = {".ogg", ".opus", ".mp3", ".wav", ".flac", ".mid", ".midi", ".chart", ".ini", ".png", ".jpg",
                ".jpeg", ".webm", ".mp4", ".avi", ".mkv", ".txt", ".json", ".bak", ".orig", ".dta", ".mogg",
                ".sng", ".zip", ".rar", ".7z", ".exe", ".dll", ".lnk", ".url", ".tmp"}


def con_backup_dir(staging):
    """Where committed CON files are moved: outside the library, next to the staging folder."""
    return Path(staging).resolve().parent / "con-backups"


def con_work_dir(staging):
    return Path(staging) / "_con"


def find_cons(roots):
    """Rock Band CON packages under roots (detected by their file header, not their name), and
    extracted CONs: folders holding songs/songs.dta (their folder is yielded, and not looked into)."""
    for root in map(Path, roots):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            if any(d.lower() == "songs" for d in dirnames) and con.is_rb_folder(dirpath):
                dirnames[:] = []
                yield Path(dirpath).resolve()
                continue
            for f in filenames:
                p = Path(dirpath) / f
                if p.suffix.lower() in NOT_CON_EXTS or f.lower() == "desktop.ini":
                    continue
                try:
                    if p.stat().st_size < 64 * 1024:
                        continue
                except OSError:
                    continue
                if con.looks_like_con(p):
                    yield p.resolve()


def find_songs(roots):
    """Song folders under roots that have a single song audio file and no separate stems yet."""
    for root in map(Path, roots):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            names = {f.lower() for f in filenames}
            has_audio = any(f"song{ext}" in names for ext in stemsplit.SONG_EXTS)
            if not has_audio or not names & {"song.ini", "notes.mid", "notes.chart"}:
                continue
            song_dir = Path(dirpath).resolve()
            if not stemsplit.existing_stems(song_dir):
                yield song_dir


def find_sngs(roots):
    """.sng packages under roots holding a single song audio file and a chart, with no stems yet
    (and no song.<ext>.orig: committed here already). Only each package's file index is read."""
    for root in map(Path, roots):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for f in filenames:
                if not f.lower().endswith(".sng"):
                    continue
                path = Path(dirpath) / f
                try:
                    names = {n.lower() for n in sngfile.file_names(path)}
                except (OSError, ValueError, IndexError, UnicodeError):
                    continue
                stems = any(Path(n).suffix in stemsplit.AUDIO_EXTS and Path(n).stem in stemsplit.STEM_FILE_NAMES
                            for n in names)
                backup = any(n.startswith("song.") and n.endswith(".orig") for n in names)
                if (any(f"song{ext}" in names for ext in stemsplit.SONG_EXTS) and not stems and not backup
                        and names & set(stemsplit.CHART_NAMES)):
                    yield path.resolve()


def _official_sng(path):
    """stemsplit.official_chart() for a .sng, from its metadata."""
    meta = {k.lower(): v for k, v in sngfile.read_index(path)[0].items()}

    def has_vocals():
        try:
            return int(meta.get("diff_vocals", -1)) >= 0
        except ValueError:
            return False

    return stemsplit.official_charter(f"{meta.get('charter', '')}, {meta.get('frets', '')}", has_vocals,
                                      meta.get("icon") or meta.get("source") or "")


def _con_stat(path):
    """(size, mtime) a CON is re-inspected on: of the file, or of every file in an extracted CON."""
    if path.is_dir():
        sts = [p.stat() for p in path.rglob("*") if p.is_file()]
        return sum(st.st_size for st in sts), int(max((st.st_mtime for st in sts), default=0))
    st = path.stat()
    return st.st_size, int(st.st_mtime)


# ---------------------------------------------------------------- .sng packages
# A .sng is worked on as a folder: it's unpacked into staging/_sng/, the usual split, vocal and
# undo code runs on that copy, and whatever changes the copy packs it back into the .sng.
# Backups (song.<ext>.orig, notes.mid.orig, ...) and the commit record go inside the package,
# so undo works as it does for folders and the library keeps a single file.

def is_sng(source):
    return Path(str(source)).suffix.lower() == ".sng"


def sng_work_dir(staging, source):
    key = hashlib.sha1(str(source).encode()).hexdigest()[:8]
    return Path(staging) / "_sng" / key / con.safe_folder_name(Path(source).stem)


def _sng_unpack(staging, source):
    """Unpack a .sng into its work folder, replacing what was there. Returns the folder."""
    work = sng_work_dir(staging, source)
    if work.parent.exists():
        shutil.rmtree(work.parent)
    sngfile.extract(source, work)
    return work


def _sng_open_for_change(staging, source, sha1=None):
    """(freshly unpacked folder, function that packs it back into the .sng) for a change to a .sng.

    sha1: what the .sng must still be (the one that was split), if it matters."""
    if not Path(source).is_file():
        raise ValueError(f"{Path(source).name} no longer exists")
    if sha1 and _sha1(source) != sha1:
        raise ValueError(f"{Path(source).name} has changed since it was split; re-split it first")
    work = _sng_unpack(staging, source)
    return work, lambda: sngfile.pack(work, source)


# ---------------------------------------------------------------- settings

DEFAULT_SETTINGS = {"roots": [], "model": stemsplit.DEFAULT_MODEL, "auto_variants": True, "auto_backing": True,
                    "auto_drums": True, "retry_failed": False,
                    "charter_name": ""}  # added to song.ini's charter credits for charts made or fixed here


def load_settings(staging):
    try:
        saved = json.loads((Path(staging) / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    return {**DEFAULT_SETTINGS, **{k: v for k, v in saved.items() if k in DEFAULT_SETTINGS}}


def save_settings(staging, settings):
    path = Path(staging) / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- queue

def scan(roots, staging, retry_failed=False):
    """Register newly found songs (folders and convertible CONs) as pending.

    Returns (found count, list of sources to split, {CON status: count},
    {status: [names]} for found songs that won't be split, e.g. ones you skipped)."""
    sync_staged(staging)
    found = list(find_songs(roots))
    sngs = list(find_sngs(roots))
    official = [d for d in found if stemsplit.official_chart(d)]  # never split, whatever their status
    official += [p for p in sngs if _official_sng(p)]
    found = [d for d in found if d not in official]
    sngs = [p for p in sngs if p not in official]
    cons = {}
    for path in find_cons(roots):  # inspect each CON once; re-inspect only if the file changes
        cons[str(path)] = _con_stat(path)
    with edit_state(staging) as state:
        cache = state.setdefault("cons", {})
    for key, (size, mtime) in cons.items():
        c = cache.get(key)
        if (not c or c.get("size") != size or c.get("mtime") != mtime
                or (c.get("status") == "convertible" and "charter" not in c)):  # looked at before charters were
            cache[key] = {**con.inspect(key), "size": size, "mtime": mtime}
    con_counts = {}
    with edit_state(staging) as state:
        state["cons"] = {k: v for k, v in cache.items() if k in cons}
        for song_dir in found:
            if str(song_dir) not in state["songs"]:
                set_song(state, song_dir, status="pending")
        for sng in sngs:
            if str(sng) not in state["songs"]:
                set_song(state, sng, status="pending", kind="sng", name=sng.stem)
        for key, info in state["cons"].items():
            con_counts[info["status"]] = con_counts.get(info["status"], 0) + 1
            if info["status"] == "convertible" and key not in state["songs"]:
                set_song(state, key, status="pending", kind="con", name=f"{info['artist']} - {info['name']}")
        todo = [Path(s) for s, e in state["songs"].items()
                if e["status"] == "pending" or (retry_failed and e["status"] == "failed")]
        # Found this time but not going to be split: say why, so the count isn't a mystery.
        found_keys = ([str(d) for d in found + sngs]
                      + [k for k, v in state["cons"].items() if v["status"] == "convertible"])
        held = {"official": [d.name for d in official]} if official else {}
        todo = [s for s in todo if s not in official and state["cons"].get(str(s), {}).get("status") != "official"]
        for key in found_keys:
            e = state["songs"].get(key, {})
            if e.get("status") in ("skipped", "split", "failed") and Path(key) not in todo:
                held.setdefault(e["status"], []).append(e.get("name", Path(key).name))
    todo = [s for s in todo if (s.exists() if str(s) in cons else s.is_file() if is_sng(s) else stemsplit.song_audio(s))]
    return len(found) + len(sngs) + con_counts.get("convertible", 0), todo, con_counts, held


def describe_held(held):
    labels = {"skipped": ("you skipped earlier", "un-skip under Skipped on the left to split it"),
              "split": ("already split and waiting for your review", ""),
              "official": ("charted by Harmonix or Neversoft", ""),
              "failed": ("failed before", "tick “Retry songs that failed before” to try again")}
    parts = []
    for status, names in sorted(held.items()):
        label, hint = labels[status]
        parts.append(f"{len(names)} {label} ({', '.join(sorted(names))})" + (f", {hint}" if hint else ""))
    return "; ".join(parts)


def _split_source(source, model, staging, entry):
    """Split a song folder, or extract a CON into staging and split that."""
    if entry.get("kind") == "sng":
        work = _sng_unpack(staging, source)
        extra = {"sng": {"path": str(source), "sha1": _sha1(source), "work_dir": str(work)}}
        return stemsplit.split_song(work, model, staging, source=str(source), extra=extra)
    if entry.get("kind") != "con":
        return stemsplit.split_song(source, model, staging)
    key = hashlib.sha1(str(source).encode()).hexdigest()[:8]
    work = con_work_dir(staging) / key / con.safe_folder_name(entry["name"])
    if work.parent.exists():
        shutil.rmtree(work.parent)
    con.extract(source, work)
    extra = {"con": {"path": str(source), "sha1": _sha1(source), "work_dir": str(work), "folder_name": work.name}}
    return stemsplit.split_song(work, model, staging, source=str(source), extra=extra)


def suggested_fill(report):
    """Charted stems the model mostly missed, in fill priority order."""
    low = {stem for stem, e in report["stems"].items()
           if report["charted"].get(stem) and e.get("chart_coverage") is not None
           and e["chart_coverage"] < stemsplit.FLAG_COVERAGE}
    return [s for s in stemsplit.FILL_ORDER if s in low]


def run_queue(roots, staging, model=stemsplit.DEFAULT_MODEL, retry_failed=False, limit=0, auto_variants=True,
              log=print, progress=None, should_stop=lambda: False, auto_backing=True, auto_drums=True):
    """Split every pending song under roots. Safe to interrupt; re-running carries on.

    auto_variants: for flagged songs, also build a "fill from other + gated song" variant.
    auto_backing: for songs that likely have backing vocals, also build a lead/backing variant.
    auto_drums: for songs with no drums charted, chart them from the drum stem.
    progress(dict) is called before each song and at the end; should_stop() is checked between songs.
    """
    staging = Path(staging)
    found, todo, con_counts, held = scan(roots, staging, retry_failed)
    if limit:
        todo = todo[:limit]
    names = {s: e.get("name", Path(s).name) for s, e in load_state(staging)["songs"].items()}
    log(f"Found {found} single-file songs; {len(todo)} to split now.")
    if held:
        log("Not splitting: " + describe_held(held))
    if con_counts:
        log("CONs (files and extracted folders): " + describe_cons(con_counts))
    stats = {"total": len(todo), "done": 0, "flagged": 0, "failed": 0, "current": None, "eta_min": None}
    t0 = time.time()
    for i, song_dir in enumerate(todo, 1):
        if should_stop():
            log("Stopped. Start again any time to carry on where it left off.")
            break
        if stats["done"] + stats["failed"]:
            per_song = (time.time() - t0) / (stats["done"] + stats["failed"])
            stats["eta_min"] = round(per_song * (len(todo) - i + 1) / 60)
        name = names.get(str(song_dir), song_dir.name)
        stats["current"] = name
        if progress:
            progress(dict(stats))
        eta = f", ~{stats['eta_min']} min left" if stats["eta_min"] is not None else ""
        log(f"[{i}/{len(todo)}{eta}] {name}")
        try:
            report = split_one(staging, song_dir, model, auto_variants, log, auto_backing, auto_drums)
        except Exception:  # keep going; the song is marked failed with the reason
            stats["failed"] += 1
            continue
        stats["done"] += 1
        stats["flagged"] += bool(report["flags"])
    stats["current"] = None
    if progress:
        progress(dict(stats))
    log(f"Split {stats['done']} songs ({stats['flagged']} flagged for a closer listen), {stats['failed']} failed.")
    return stats


def split_one(staging, song_dir, model=stemsplit.DEFAULT_MODEL, auto_variants=True, log=print, auto_backing=True,
              auto_drums=True):
    """Split one song (folder or CON) and stage it for review. Returns the report.

    On failure the song is marked failed with the reason, and the error is raised again."""
    staging = Path(staging)
    try:
        entry = load_state(staging)["songs"].get(str(song_dir), {})
        folder, report = _split_source(song_dir, model, staging, entry)
    except Exception as e:
        log(f"   FAILED: {e}")
        with edit_state(staging) as state:
            set_song(state, song_dir, status="failed", error=f"{type(e).__name__}: {e}")
        raise
    return _staged_split(staging, song_dir, folder, report, auto_variants, log, auto_backing, auto_drums)


def _staged_split(staging, source, folder, report, auto_variants, log, auto_backing=True, auto_drums=True, **fields):
    """Mark a song split and waiting for review; for flagged songs and songs that likely have backing
    vocals, also prepare a variant. Songs with no drums charted get a drum chart first. Returns the report."""
    if auto_drums:
        report = chart_new_drums(staging, folder, report, log)
    kept = [e["file"] for e in report["stems"].values() if e.get("kept") and e["file"] != "song"]
    log(f"   {report['seconds']}s, stems: {', '.join(kept) or 'none'}")
    for flag in report["flags"]:
        log(f"   ! {flag}")
    backing = split_new_backing(staging, folder, report, log) if auto_backing else None
    with edit_state(staging) as state:
        if fields.get("resplit"):  # skip() puts back what's known about the stems the song has now
            backing = {**(backing or {}), "before_resplit": state["songs"].get(str(source), {}).get("backing")}
        set_song(state, source, status="split", staged=folder, flags=report["flags"], error=None, backing=backing, **fields)
    fill = suggested_fill(report) if auto_variants and report["flags"] else []
    if fill:
        try:
            stemsplit.remix(staging / folder, fill, -15.0)
            log(f"   prepared variant: {'+'.join(stemsplit.FILL_LABEL[s] for s in fill)} from other, song gated")
        except Exception as e:
            log(f"   (could not prepare variant: {e})")
    return report


def chart_new_drums(staging, folder, report, log=print):
    """Chart the drums of a newly split song that has none charted but has drums to hear. Returns its report."""
    import drums
    if not drums.worth_charting(report) or not drums.available()[0]:
        return report
    try:
        new = drums.add_drums(Path(staging) / folder, lambda *a: None, load_settings(staging)["charter_name"])
        log(f"   no drums were charted: charted {new['drums_chart']['notes']} notes from the drum stem")
        return new
    except Exception as e:  # the split is fine without them
        log(f"   (could not chart the drums: {e})")
        return report


def add_drums(staging, folder, log=print):
    """Chart the drums of a staged split from its page. A lead/backing variant is built again, edits included."""
    import drums
    return _change_parts(staging, folder, log, lambda base: drums.add_drums(
        base, log, load_settings(staging)["charter_name"]))


def add_vocals(staging, folder, lyrics, log=print):
    """Chart the vocals of a staged split from lyrics, keeping its lead/backing variant like add_drums()."""
    import vocals
    with edit_state(staging) as state:  # kept so a re-split can offer them again
        set_song(state, stemsplit.read_manifest(vocals.base_folder(staging, folder))["source"], lyrics=lyrics, instrumental=False)
    return _change_parts(staging, folder, log, lambda base: vocals.add_vocals(
        base, lyrics, log, load_settings(staging)["charter_name"]))


def remove_part(staging, folder, part, log=print):
    """Take a generated part ("vocals" or "drums") out of a staged split again."""
    import vocals
    return _change_parts(staging, folder, log, lambda base: vocals.remove_part(base, part))


def _change_parts(staging, folder, log, change):
    """change(base folder) re-assembles a staged split, which drops its variants: build the lead/backing
    one again with the edits it had. Returns the base folder's name."""
    import vocals
    base = vocals.base_folder(staging, folder)
    source = stemsplit.read_manifest(base)["source"]
    backing = load_state(staging)["songs"].get(source, {}).get("backing") or {}
    variant = stemsplit.read_manifest(Path(staging) / backing["variant"]) if backing.get("variant") else None
    report = change(base)
    new = None
    if variant and report["stems"].get("vocals", {}).get("kept"):
        log("building the lead/backing variant again")
        try:
            new = stemsplit.remix(base, backing=True)
            if variant.get("edits"):
                save_backing_edits(staging, new, variant["edits"])
        finally:
            stemsplit.unload_backing_model()
    with edit_state(staging) as state:
        e = state["songs"].get(source)
        if e:
            e["flags"] = report["flags"]
            if e.get("backing"):
                e["backing"] = {**{k: v for k, v in e["backing"].items() if k != "variant"}, **({"variant": new} if new else {})}
    return base.name


def split_new_backing(staging, folder, report, log=print):
    """Check a newly split song for backing vocals; if it likely has them, build the variant with the lead
    in vocals.ogg and the backing vocals in song.ogg. Returns what to keep in the state as "backing"."""
    raw = Path(staging) / folder / "raw" / "vocals.ogg"
    if not report["stems"].get("vocals", {}).get("kept") or not raw.exists():
        return None
    try:
        probe = stemsplit.probe_backing(*stemsplit.read_audio(raw))
        probe.update(verdict=backing_verdict(probe), checked=_now())
        if probe["verdict"] == "likely":
            probe["variant"] = stemsplit.remix(Path(staging) / folder, backing=True)
            log("   likely has backing vocals: prepared a variant with them in song.ogg")
        return probe
    except Exception as e:  # the plain split is fine without it
        log(f"   (could not check or split the backing vocals: {e})")
        return None
    finally:
        stemsplit.unload_backing_model()


def describe_cons(counts):
    labels = {"convertible": "single-mix, will be split", "encrypted": "encrypted audio, skipped",
              "multitrack": "already have separate tracks, skipped", "pack": "multi-song packs, skipped",
              "unsupported": "unreadable, skipped",
              "official": "charted by Harmonix or Neversoft, skipped"}
    return "; ".join(f"{n} {labels.get(k, k)}" for k, n in sorted(counts.items()))


def cmd_queue(args):
    try:
        run_queue(args.roots, args.staging, args.model, args.retry_failed, args.limit,
                  auto_variants=not args.no_variants, auto_backing=not args.no_backing,
                  auto_drums=not args.no_drums,
                  log=lambda m: print(m, flush=True))
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on where it left off.")


def vocals_undecided(entry, manifest):
    """True when a staged split has no vocals charted and it hasn't been marked as an instrumental."""
    return bool(manifest) and manifest.get("charted", {}).get("vocals") is False and not entry.get("instrumental")


def set_instrumental(staging, source, value):
    with edit_state(staging) as state:  # not set_song: for a committed song, "updated" is when it was committed
        state["songs"][str(source)]["instrumental"] = bool(value)


def commit_ready(staging):
    """Commit the plain split of every unflagged song waiting for review. Returns (committed, errors).

    Songs with a lead/backing split prepared are left for review (the page lists them under "Backing vocals
    to review"). So are songs with no vocals charted, unless marked as instrumentals."""
    committed, errors = [], []
    manifests = staged_folders(staging)
    for source, e in list(load_state(staging)["songs"].items()):
        if e.get("status") != "split" or e.get("flags") or not e.get("staged"):
            continue
        if vocals_undecided(e, manifests.get(e["staged"])):
            continue
        variant = (e.get("backing") or {}).get("variant")
        if variant in manifests and manifests[variant]["source"] == source:
            continue
        try:
            commit(staging, e["staged"])
            committed.append(e["name"])
        except (ValueError, OSError) as err:
            errors.append(f"{e['name']}: {err}")
    return committed, errors


# ---------------------------------------------------------------- commit / skip / undo

def _sha1(path):
    """SHA-1 of a file; for a folder (an extracted CON), of every file's name and contents."""
    if Path(path).is_dir():
        h = hashlib.sha1()
        for p in sorted(q for q in Path(path).rglob("*") if q.is_file()):
            h.update(p.relative_to(path).as_posix().lower().encode() + b"\0" + _sha1(p).encode())
        return h.hexdigest()
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_staged(staging, source):
    for folder, m in staged_folders(staging, source, kinds=("split", "vocals", "backing")).items():
        shutil.rmtree(Path(staging) / folder, ignore_errors=True)
        work = Path((m.get("con") or {}).get("work_dir", ""))
        if m.get("con") and con_work_dir(staging).resolve() in work.resolve().parents:
            shutil.rmtree(work.parent, ignore_errors=True)
    if is_sng(source):
        shutil.rmtree(sng_work_dir(staging, source).parent, ignore_errors=True)
    shutil.rmtree(resplit_work_dir(staging, source).parent, ignore_errors=True)


def commit(staging, folder):
    """Write a staged split (base or variant) into its song folder."""
    staging = Path(staging)
    staged = staging / folder
    m = stemsplit.read_manifest(staged)
    if not m or m.get("kind") != "split":
        raise ValueError("not a staged split")
    if m.get("con"):
        return _commit_con(staging, staged, m)
    if m.get("resplit"):
        return _commit_resplit(staging, staged, m)
    source, finish = m["source"], None
    if m.get("sng"):  # committed into an unpacked copy, which is then packed back into the .sng
        song_dir, finish = _sng_open_for_change(staging, source, m["sng"]["sha1"])
    else:
        song_dir = Path(source)
    song_file = m.get("song_file", "song.ogg")
    song = song_dir / song_file
    backup = song_file + ".orig"
    if not song.exists():
        raise ValueError(f"{song} no longer exists")
    if list(song_dir.glob("song.*.orig")) or (song_dir / RECORD_NAME).exists():
        raise ValueError(f"{song_dir.name} already has a backup or commit record; undo or tidy it first")
    if _sha1(song) != _sha1(staged / m.get("original_file", "original.ogg")):
        raise ValueError(f"{song_file} has changed since it was split; re-split it first")
    new_files = sorted(p.name for p in staged.glob("*.ogg") if not p.name.startswith("original."))
    # song.ogg may only be overwritten when it is the file being replaced
    before = _before_backing(staged, m)
    clash = [n for n in new_files + list(before) if n != song_file and (song_dir / n).exists()]
    if clash or stemsplit.existing_stems(song_dir):
        raise ValueError(f"song folder already has files that would be overwritten: {', '.join(clash or stemsplit.existing_stems(song_dir))}")
    chart = _generated_chart(m)
    if chart:
        _check_chart_source(song_dir, _chart_origin(m), chart)

    # Copy to temporary names first, so a failure part-way leaves the song folder as it was.
    tmp = []
    try:
        for name in new_files:
            shutil.copy2(staged / name, song_dir / (name + TMP_SUFFIX))
            tmp.append(name)
        for name, src in [*chart, *before.items()]:
            shutil.copy2(src, song_dir / (name + TMP_SUFFIX))
            tmp.append(name)
        song.rename(song_dir / backup)
    except Exception:
        for name in tmp:
            (song_dir / (name + TMP_SUFFIX)).unlink(missing_ok=True)
        raise
    chart_backups = _back_up_chart(song_dir, _chart_origin(m), chart) if chart else {}
    for name in tmp:
        os.replace(song_dir / (name + TMP_SUFFIX), song_dir / name)
    record = {"committed": _now(), "variant": _variant_label(m), "model": m.get("model"),
              "files": [n for n in new_files if n != song_file], "replaced": song_file, "backup": backup}
    if chart:
        record["chart_backups"] = chart_backups
        record["files"] += [n for n, _ in chart if n not in chart_backups]
    _record_backing(record, m, before)
    (song_dir / RECORD_NAME).write_text(json.dumps(record, indent=2), encoding="utf-8")
    if finish:
        finish()
    with edit_state(staging) as state:
        set_song(state, source, status="committed", staged=None, variant=record["variant"], needs_drums=False,
                 files=record["files"], flags=m.get("flags", []))
        _state_backing(state["songs"][str(source)], record, m)
    _remove_staged(staging, source)
    return record


CHART_FILES = ("notes.mid", "song.ini")
# A notes.chart is converted to notes.mid when vocals are added, and kept only as a backup:
# with both files in the folder, the game would pick one of them.
RETIRED_CHART = "notes.chart"


# The chart editor (chartedit.py) keeps the chart as it was before the first edit with this suffix.
EDIT_SUFFIX = ".preedit"


def _chart_origin(m):
    """{"source_file", "source_sha1"}: the song's own chart that a staged generated chart was made from."""
    return m.get("chart_origin") or m["vocals_chart"]


def _chart_parts(m):
    return [p for p in ("vocals", "drums") if m.get(f"{p}_chart")]


def _record_chart(record, chart, backups, kept, parts, song_dir):
    """Note in a commit record that a generated chart was written; returns the files it added.

    kept: chart files whose original was already kept, by parts charted here before."""
    added = [n for n, _ in chart if n not in backups and n not in kept and n not in record.get("files", [])]
    if record.get("vocals"):  # charted here before: same record, now also any new files
        v = record["vocals"]
        v.update(added=_now(), files=v["files"] + added, chart_backups={**v["chart_backups"], **backups},
                 parts=sorted({*v.get("parts", ["vocals"]), *parts}))
    elif not kept:
        record["vocals"] = {"added": _now(), "files": added, "chart_backups": backups, "parts": sorted(parts)}
    # else parts that came with the split's commit: undoing the whole commit restores the original
    record["files"] = record.get("files", []) + added
    record["chart_backups"] = {**record.get("chart_backups", {}), **backups}
    if kept:  # edits made since then are part of the new chart
        for name in CHART_FILES:
            if not record.get("vocals", {}).get("edited_before"):
                (song_dir / (name + EDIT_SUFFIX)).unlink(missing_ok=True)
    elif record.get("vocals") and (song_dir / ("notes.mid" + EDIT_SUFFIX)).exists():
        record["vocals"]["edited_before"] = True
    return added


def parts_added(record):
    """The parts charted here for a committed song after its first commit: e.g. ["drums"]."""
    v = (record or {}).get("vocals")
    return v.get("parts", ["vocals"]) if v else []


def _undo_edits(song_dir, record, backups):
    """Undoing a whole commit: put back the chart from before any edits, or drop that copy if it's a
    later one than the song's own chart (which .orig holds)."""
    stale = "notes.mid" in backups and not (record.get("vocals") or {}).get("edited_before")
    for name in CHART_FILES:
        kept = song_dir / (name + EDIT_SUFFIX)
        if kept.exists():
            kept.unlink() if stale else os.replace(kept, song_dir / name)


def _check_chart_source(song_dir, vocals_chart, chart, kept=()):
    """Refuse to commit a generated chart if the song's own chart changed or a backup is in the way.

    kept: chart files whose .orig backup is already the song's own (vocals charted here before)."""
    source = vocals_chart.get("source_file", "notes.mid")
    if not (song_dir / source).exists() or _sha1(song_dir / source) != vocals_chart["source_sha1"]:
        raise ValueError(f"{source} has changed since the new part was charted; chart it again")
    names = [n for n, _ in chart] + ([RETIRED_CHART] if source == RETIRED_CHART else [])
    old = [n + ".orig" for n in names if n not in kept and (song_dir / (n + ".orig")).exists()]
    if old:
        raise ValueError(f"{song_dir.name} already has {', '.join(old)}; move it out of the way first")


def _back_up_chart(song_dir, vocals_chart, chart):
    """Keep the song's own chart files as .orig (like the audio). Returns {file: backup}."""
    backups = {}
    names = [n for n, _ in chart] + ([RETIRED_CHART] if vocals_chart.get("source_file") == RETIRED_CHART else [])
    for name in names:
        if (song_dir / name).exists():
            os.replace(song_dir / name, song_dir / (name + ".orig"))
            backups[name] = name + ".orig"
    return backups


def _generated_chart(m):
    """[(file name, staged path)] of a chart made here (vocals or drums added), else []."""
    if not _chart_parts(m):
        return []
    files = [(n, Path(m["chart_dir"]) / n) for n in CHART_FILES if (Path(m["chart_dir"]) / n).exists()]
    if not files:
        raise ValueError("the generated chart is missing; chart the vocals or drums again")
    return files


def _variant_label(m):
    variant = m.get("variant") or "plain split"
    if not m.get("variant") and m.get("variant_of"):  # variants made before the label was stored
        variant = m["song"][len(m["variant_of"]):].strip().strip("[]") or variant
    return variant


def _before_backing(staged, m):
    """For a variant with the backing vocals in song.ogg: {file name to keep: the stem as it was before},
    so the committed song's backing vocals can be put back or edited again (see commit_backing).
    Also writes the variant's edits into its files."""
    src = {n + BACKING_SUFFIX: staged / "before" / n for n in BACKING_FILES}
    if not m.get("backing_model") or not all(p.exists() for p in src.values()):
        return {}
    if m.get("edits"):
        apply_backing_edits(staged, m)
    if is_sng(m["source"]):  # its backing vocals can't be put back or edited again yet
        return {}
    return src


def _record_backing(record, m, before):
    if before:
        record["backing"] = {"moved": _now(), "model": m["backing_model"], "edits": m.get("edits") or [],
                             "backups": {n: n + BACKING_SUFFIX for n in BACKING_FILES}}
        record["files"] += [n for n in before if n not in record["files"]]


def _state_backing(entry, record, m):
    """Carry the check done when the song was split over to the committed song."""
    b = {k: v for k, v in (entry.get("backing") or {}).items() if k not in ("variant", "before_resplit")}
    if record.get("backing"):
        b.update(moved=record["backing"]["moved"], moved_db=m.get("backing_db"), edited=len(m.get("edits") or []),
                 edits_kept=True)
    entry["backing"] = b or None


def _commit_con(staging, staged, m):
    """Create a song folder next to the CON from the staged split, then move the CON to the backup folder."""
    info = m["con"]
    con_path = Path(info["path"])
    work = Path(info["work_dir"])
    if not con_path.exists():
        raise ValueError(f"{con_path.name} no longer exists")
    if _sha1(con_path) != info["sha1"]:
        raise ValueError(f"{con_path.name} has changed since it was split; re-split it first")
    target = con_path.parent / info["folder_name"]
    # A CON with no extension (or an extracted CON folder) is often named exactly "Artist - Title":
    # that's fine, as the CON is moved out of the way before the new folder takes its place.
    if target.exists() and not target.samefile(con_path):
        raise ValueError(f"a folder named \"{target.name}\" already exists next to the CON file")
    building = target.with_name(target.name + TMP_SUFFIX)
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir()
    created, chart = [], dict(_generated_chart(m))
    before = _before_backing(staged, m)
    try:
        for extra in ("notes.mid", "song.ini", "album.png"):
            src = chart.get(extra, work / extra)
            if src.exists():
                shutil.copy2(src, building / extra)
                created.append(extra)
        for p in sorted(staged.glob("*.ogg")):
            if not p.name.startswith("original."):
                shutil.copy2(p, building / p.name)
                created.append(p.name)
        for name, src in before.items():
            shutil.copy2(src, building / name)
        backup_dir = con_backup_dir(staging) / hashlib.sha1(str(con_path).encode()).hexdigest()[:8]
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / con_path.name
        shutil.move(str(con_path), str(backup))
    except Exception:
        shutil.rmtree(building, ignore_errors=True)
        raise
    try:
        os.replace(building, target)
    except Exception:
        shutil.move(str(backup), str(con_path))
        shutil.rmtree(building, ignore_errors=True)
        raise
    record = {"committed": _now(), "variant": _variant_label(m), "model": m.get("model"), "files": created,
              "con": {"original": str(con_path), "backup": str(backup)}}
    _record_backing(record, m, before)
    (target / RECORD_NAME).write_text(json.dumps(record, indent=2), encoding="utf-8")
    with edit_state(staging) as state:
        set_song(state, con_path, status="committed", staged=None, variant=record["variant"], files=created,
                 flags=m.get("flags", []), folder=str(target), con_backup=str(backup))
        _state_backing(state["songs"][str(con_path)], record, m)
    _remove_staged(staging, con_path)
    return record


def _undo_con(staging, folder, record):
    original, backup = Path(record["con"]["original"]), Path(record["con"]["backup"])
    # the folder took the CON's own name (an extensionless CON or extracted folder named "Artist - Title"): it must go first
    in_place = original.exists() and original.samefile(folder)
    if original.exists() and not in_place:
        raise ValueError(f"{original.name} already exists again in the library; not overwriting it")
    if not backup.exists():  # a file, or a folder for an extracted CON
        raise ValueError(f"the backed-up CON is missing: {backup}")
    # the folder came from the CON, so chart backups from adding vocals later go too
    ours = {n for n in record["files"] + [b for b in record.get("chart_backups", {}).values() if b.endswith(".orig")]
            if Path(n).name == n} | {RECORD_NAME} | {n + EDIT_SUFFIX for n in CHART_FILES}
    if in_place:
        extra = sorted(p.name for p in folder.iterdir() if p.name not in ours)
        if extra:
            raise ValueError(f"{folder.name} has files added since the commit ({', '.join(extra)}); move them out "
                             "first, as the CON goes back in the folder's place")
    else:
        shutil.move(str(backup), str(original))
    for name in ours - {RECORD_NAME}:
        (folder / name).unlink(missing_ok=True)
    (folder / RECORD_NAME).unlink()
    if in_place:
        folder.rmdir()
        shutil.move(str(backup), str(original))
    else:
        with contextlib.suppress(OSError):
            folder.rmdir()  # only removed if nothing else was added to it since
    with contextlib.suppress(OSError):
        backup.parent.rmdir()
    with edit_state(staging) as state:
        set_song(state, original, status="pending", staged=None, variant=None, files=None, flags=[],
                 folder=None, con_backup=None, needs_vocals=False, vocals_added=False, revocal=False, vocals_checked=None,
                 needs_drums=False, drums_added=False, backing=None)
    _remove_staged(staging, original)  # a vocal chart staged for the committed song
    return record


def undo(staging, source):
    """Remove the files a commit added and restore the original song audio (or CON file).

    source: a song folder, a .sng, or a CON file path that was converted."""
    entry = load_state(staging)["songs"].get(str(source), {})
    if entry.get("kind") == "con" and entry.get("folder"):
        source = entry["folder"]
    finish = None
    if entry.get("kind") == "sng":
        song_dir, finish = _sng_open_for_change(staging, source)
    else:
        song_dir = Path(source)
    record_path = song_dir / RECORD_NAME
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("con"):
            return _undo_con(staging, song_dir, record)
    if not record_path.exists():
        raise ValueError(f"no commit to undo in {song_dir.name}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    backup, replaced = record.get("backup", "song.ogg.orig"), record.get("replaced", "song.ogg")
    if Path(backup).name != backup or Path(replaced).name != replaced or not (song_dir / backup).exists():
        raise ValueError(f"the backup of the original audio is missing in {song_dir.name}")
    chart_backups = {n: b for n, b in record.get("chart_backups", {}).items()
                     if n in CHART_FILES + (RETIRED_CHART,) and b == n + ".orig"}
    missing = [b for b in chart_backups.values() if not (song_dir / b).exists()]
    if missing:
        raise ValueError(f"the backup of the original chart is missing in {song_dir.name}: {', '.join(missing)}")
    for name in record["files"]:
        if Path(name).name == name:  # only plain file names from our own record
            (song_dir / name).unlink(missing_ok=True)
    os.replace(song_dir / backup, song_dir / replaced)
    for name, bak in chart_backups.items():
        os.replace(song_dir / bak, song_dir / name)
    _undo_edits(song_dir, record, chart_backups)
    record_path.unlink()
    if finish:
        finish()
    with edit_state(staging) as state:
        set_song(state, source, status="pending", staged=None, variant=None, files=None, flags=[],
                 needs_vocals=False, vocals_added=False, revocal=False, vocals_checked=None,
                 needs_drums=False, drums_added=False, backing=None)
    _remove_staged(staging, source)  # a vocal chart staged for the committed song
    return record


# ---------------------------------------------------------------- splitting a committed song again
# The original song audio (song.<ext>.orig) is copied with the chart into staging/_resplit/ and
# split from there, so the song folder doesn't change until the new split is committed. That
# commit swaps the stems the last commit added for the new ones and keeps the commit record's
# backups, so undo still gives back the original song. Skipping it keeps the stems it had.

def resplit_work_dir(staging, source):
    key = hashlib.sha1(str(source).encode()).hexdigest()[:8]
    return Path(staging) / "_resplit" / key / con.safe_folder_name(Path(source).stem if is_sng(source) else Path(source).name)


def _resplit_record(song_dir):
    record = _read_record(song_dir)
    if record is None or record.get("con"):
        raise ValueError(f"{song_dir.name} has no commit record with its original song audio")
    backup, replaced = record.get("backup", ""), record.get("replaced", "")
    if not backup or Path(backup).name != backup or Path(replaced).name != replaced or not (song_dir / backup).exists():
        raise ValueError(f"the backup of the original audio is missing in {song_dir.name}")
    return record


def resplit(staging, source, model=stemsplit.DEFAULT_MODEL, auto_variants=True, log=print, auto_backing=True,
            auto_drums=True):
    """Split a committed song again from its original audio, staged for review. Returns the report."""
    staging = Path(staging)
    entry = load_state(staging)["songs"].get(str(source), {})
    if entry.get("status") != "committed" or entry.get("kind") == "con":
        raise ValueError("only songs split and committed here (not converted from a CON) can be split again")
    song_dir = _song_folder(staging, source, entry, fresh=True)
    record = _resplit_record(song_dir)
    work = resplit_work_dir(staging, source)
    if work.parent.exists():
        shutil.rmtree(work.parent)
    work.mkdir(parents=True)
    shutil.copy2(song_dir / record["backup"], work / record["replaced"])
    for name in ("notes.mid", "notes.chart", "song.ini"):
        if (song_dir / name).exists():
            shutil.copy2(song_dir / name, work / name)
    extra = {"resplit": {"work_dir": str(work), "backup_sha1": _sha1(song_dir / record["backup"])}}
    try:
        folder, report = stemsplit.split_song(work, model, staging, source=str(source), extra=extra)
    except Exception as e:
        log(f"   FAILED: {e}")
        shutil.rmtree(work.parent, ignore_errors=True)
        raise
    return _staged_split(staging, source, folder, report, auto_variants, log, auto_backing, auto_drums, resplit=True)


def _commit_resplit(staging, staged, m):
    """Swap the stems a committed song has for the ones it was split into again."""
    source, finish = m["source"], None
    entry = load_state(staging)["songs"].get(source, {})
    if entry.get("kind") == "sng":
        song_dir, finish = _sng_open_for_change(staging, source)
    else:
        song_dir = Path(source)
    record = _resplit_record(song_dir)
    if _sha1(song_dir / record["backup"]) != m["resplit"]["backup_sha1"]:
        raise ValueError(f"{record['backup']} has changed since the song was split again; split it again")
    replaced = record["replaced"]
    old = [n for n in record.get("files", []) + [replaced]
           if Path(n).name == n and Path(n).suffix.lower() in stemsplit.AUDIO_EXTS]
    new_files = sorted(p.name for p in staged.glob("*.ogg") if not p.name.startswith("original."))
    clash = [n for n in new_files if n not in old and (song_dir / n).exists()]
    if clash:
        raise ValueError(f"song folder already has files that would be overwritten: {', '.join(clash)}")
    chart = _generated_chart(m)  # vocals or drums charted from the new split
    kept = set(record.get("chart_backups", {}))
    if chart:
        _check_chart_source(song_dir, _chart_origin(m), chart, kept)

    before = _before_backing(staged, m)
    tmp = []
    try:
        for name in new_files:
            shutil.copy2(staged / name, song_dir / (name + TMP_SUFFIX))
            tmp.append(name)
        for name, src in [*chart, *before.items()]:
            shutil.copy2(src, song_dir / (name + TMP_SUFFIX))
            tmp.append(name)
    except Exception:
        for name in tmp:
            (song_dir / (name + TMP_SUFFIX)).unlink(missing_ok=True)
        raise
    for name in old:
        if name not in new_files:
            (song_dir / name).unlink(missing_ok=True)
    backups = _back_up_chart(song_dir, _chart_origin(m), [(n, p) for n, p in chart if n not in kept]) if chart else {}
    for name in tmp:
        os.replace(song_dir / (name + TMP_SUFFIX), song_dir / name)
    record["files"] = ([n for n in record.get("files", []) if n not in old]
                       + [n for n in new_files if n != replaced])
    if chart:
        _record_chart(record, chart, backups, kept, _chart_parts(m), song_dir)
    moved = record.pop("backing", None)  # its stems are replaced: the files kept from moving backing vocals go
    if moved:
        old_backups = [b for b in moved.get("backups", {}).values() if Path(b).name == b]
        for name in old_backups:
            if name not in before:
                (song_dir / name).unlink(missing_ok=True)
        record["files"] = [n for n in record["files"] if n not in old_backups]
    _record_backing(record, m, before)
    record.update(variant=_variant_label(m), model=m.get("model"), resplit=_now())
    _write_record(song_dir, record)
    if finish:
        finish()
    with edit_state(staging) as state:
        set_song(state, source, status="committed", staged=None, resplit=None, variant=record["variant"],
                 files=record["files"], flags=m.get("flags", []),
                 needs_drums=False, vocals_added="vocals" in parts_added(record), drums_added="drums" in parts_added(record),
                 **({"needs_vocals": False, "revocal": True} if "vocals" in _chart_parts(m) else {}))
        _state_backing(state["songs"][str(source)], record, m)
    _remove_staged(staging, source)
    return record


# ---------------------------------------------------------------- vocals for songs committed earlier
# Songs split before their chart could be read (e.g. notes.chart songs) may have a vocals.ogg
# but no vocal part. Their vocals are charted from that vocals.ogg and staged as kind "vocals";
# committing writes only the chart (notes.mid, song.ini) and records it in the commit record,
# so undoing the whole commit still restores everything.

#
# Songs that came with their own stems (status "stems") work the same way, but were never
# committed here: their record is VOCALS_RECORD, which holds only the charted vocals and the moved
# backing vocals, so the commit record's undo (which restores split audio) never applies to them.

VOCALS_RECORD = "stemsplit-vocals.json"


def _song_folder(staging, source, entry, fresh=False):
    """The folder a song's files are in; a .sng's work folder (unpacked again if fresh)."""
    if entry.get("kind") == "sng":
        work = sng_work_dir(staging, source)
        return _sng_unpack(staging, source) if fresh or not work.is_dir() else work
    return Path(entry.get("folder") or source)  # CON songs live in the folder made from the CON


def _record_name(entry):
    return VOCALS_RECORD if entry.get("status") == "stems" else RECORD_NAME


def _read_record(song_dir, name=RECORD_NAME):
    try:
        return json.loads((Path(song_dir) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_record(song_dir, record, name=RECORD_NAME):
    if name == VOCALS_RECORD and not record.get("vocals") and not record.get("backing"):
        (Path(song_dir) / name).unlink(missing_ok=True)  # everything done here was taken back
        return
    (Path(song_dir) / name).write_text(json.dumps(record, indent=2), encoding="utf-8")


_vocals_check = threading.Lock()


def check_committed_vocals(staging):
    """Mark committed songs that have a vocals.ogg but no vocals in their chart (needs_vocals).

    Each chart is read again only when it changes; the first run reads every committed
    song's chart (a few minutes for a large library), so the review page runs this in the
    background. Results are saved as it goes. Returns how many songs need vocals, or None
    if a check is already running."""
    if not _vocals_check.acquire(blocking=False):
        return None
    try:
        found, no_drums = {}, {}

        def save():
            with edit_state(staging) as state:  # not set_song: "updated" is when the song was committed
                for source, (needs, again, key) in found.items():
                    e = state["songs"].get(source)
                    if e and e.get("status") == "committed":
                        e.update(needs_vocals=needs, revocal=again, vocals_checked=key)
                for source, (needs, key) in no_drums.items():
                    e = state["songs"].get(source)
                    if e and e.get("status") == "committed":
                        e.update(needs_drums=needs, drums_checked=key)
            found.clear()
            no_drums.clear()

        songs = {s: dict(e) for s, e in load_state(staging)["songs"].items() if e.get("status") == "committed"}
        read = 0
        for source, e in songs.items():
            if e.get("kind") == "sng":  # checked when the .sng is opened instead of unpacking each one
                continue
            song_dir = _song_folder(staging, source, e)
            chart = stemsplit.chart_file(song_dir) if song_dir.is_dir() else None
            charted = None
            if chart is not None and e.get("drums_checked") != _chart_key(chart):
                charted = stemsplit.charted_from_mid(song_dir)
                no_drums[source] = (charted is not None and charted["drums"] is False, _chart_key(chart))
                read += 1
                if read % 25 == 0:
                    save()
            if chart is None or not (song_dir / "vocals.ogg").exists() or _read_record(song_dir) is None:
                if e.get("needs_vocals") or e.get("vocals_checked"):
                    found[source] = (False, False, None)
                continue
            key = _chart_key(chart)
            if e.get("vocals_checked") != key:
                charted = charted or stemsplit.charted_from_mid(song_dir)
                found[source] = (charted is not None and charted["vocals"] is False,
                                 charted is not None and charted["vocals"] is True, key)
        save()
        return sum(1 for e in load_state(staging)["songs"].values()
                   if e.get("status") == "committed" and e.get("needs_vocals"))
    finally:
        _vocals_check.release()


def vocals_check_running():
    return _vocals_check.locked()


def stage_committed_vocals(staging, source, lyrics, log=print, again=False):
    """Chart vocals for a committed song (or one with its own stems) from its vocals.ogg, staged for review.

    again: chart them even though the chart has a vocal part (charted here or by hand); committing
    replaces it. Returns the staged folder name."""
    import vocals
    entry = load_state(staging)["songs"].get(str(source), {})
    if entry.get("status") not in ("committed", "stems"):
        raise ValueError("this song isn't committed")
    song_dir = _song_folder(staging, source, entry, fresh=True)
    record = _read_record(song_dir, _record_name(entry))
    if record is None and entry["status"] == "committed":
        raise ValueError(f"{song_dir.name} has no commit record")
    record = record or {}
    if record.get("vocals") and not again:
        raise ValueError("vocals were already added to this song; remove them first")
    with edit_state(staging) as state:  # kept so they can be offered again
        state["songs"][str(source)].update(lyrics=lyrics, instrumental=False)
    folder = next(iter(staged_folders(staging, source, kinds=("vocals",))), None)
    if folder is None:
        folder = f"{song_dir.name} [vocals]"
        if (Path(staging) / folder).exists():
            folder = f"{song_dir.name} ~{hashlib.sha1(str(source).encode()).hexdigest()[:6]} [vocals]"
    backup = record.get("backup")
    original = song_dir / backup if backup and Path(backup).name == backup else None
    vocals.stage_committed(song_dir, Path(staging) / folder, lyrics, source=str(source), original=original, log=log,
                           credit=load_settings(staging)["charter_name"])
    return folder


def _staged_vocals(staging, folder):
    staged = Path(staging) / folder
    m = stemsplit.read_manifest(staged)
    if not m or m.get("kind") != "vocals":
        raise ValueError("not a staged vocal chart")
    return staged, m


def commit_vocals(staging, folder):
    """Write a vocal chart staged for a committed song into its folder; its own chart files become .orig."""
    staged, m = _staged_vocals(staging, folder)
    entry = load_state(staging)["songs"].get(m["source"], {})
    finish = None
    if entry.get("kind") == "sng":
        song_dir, finish = _sng_open_for_change(staging, m["source"])
    else:
        song_dir = Path(m["song_dir"])
    record_name = _record_name(entry)
    record = _read_record(song_dir, record_name)
    if record is None and record_name == RECORD_NAME:
        raise ValueError(f"{song_dir.name} has no commit record any more")
    record = record or {"note": "vocals charted by yarg-stem-separator; its stems were left as they were"}
    chart = _generated_chart(m)
    # Charted again: files whose original is already kept as .orig are just replaced.
    kept = set(record.get("chart_backups", {}))
    _check_chart_source(song_dir, _chart_origin(m), chart, kept)
    tmp = []
    try:
        for name, src in chart:
            shutil.copy2(src, song_dir / (name + TMP_SUFFIX))
            tmp.append(name)
    except Exception:
        for name in tmp:
            (song_dir / (name + TMP_SUFFIX)).unlink(missing_ok=True)
        raise
    backups = _back_up_chart(song_dir, _chart_origin(m), [(n, p) for n, p in chart if n not in kept])
    for name in tmp:
        os.replace(song_dir / (name + TMP_SUFFIX), song_dir / name)
    _record_chart(record, chart, backups, kept, ["vocals"], song_dir)
    _write_record(song_dir, record, record_name)
    if finish:
        finish()
    with edit_state(staging) as state:
        e = state["songs"].get(m["source"])
        if e:
            e.update(needs_vocals=False, vocals_added="vocals" in parts_added(record), revocal=True, files=record["files"])
    shutil.rmtree(staged, ignore_errors=True)
    return record


def discard_vocals(staging, folder):
    staged, _ = _staged_vocals(staging, folder)
    shutil.rmtree(staged)


def undo_vocals(staging, source):
    """Take back the vocals (and drums) added to a committed song: its own chart and song.ini come back."""
    entry = load_state(staging)["songs"].get(str(source), {})
    finish = None
    if entry.get("kind") == "sng":
        song_dir, finish = _sng_open_for_change(staging, source)
    else:
        song_dir = _song_folder(staging, source, entry)
    record_name = _record_name(entry)
    record = _read_record(song_dir, record_name) or {}
    added = record.get("vocals")
    if not added:
        raise ValueError("no vocals were added to this song after it was committed")
    backups = {n: b for n, b in added.get("chart_backups", {}).items()
               if n in CHART_FILES + (RETIRED_CHART,) and b == n + ".orig"}
    missing = [b for b in backups.values() if not (song_dir / b).exists()]
    if missing:
        raise ValueError(f"the backup of the original chart is missing in {song_dir.name}: {', '.join(missing)}")
    for name in added.get("files", []):
        if name in CHART_FILES:
            (song_dir / name).unlink(missing_ok=True)
    for name, bak in backups.items():
        os.replace(song_dir / bak, song_dir / name)
    if not added.get("edited_before"):  # edits were made to the chart that just went
        for name in CHART_FILES:
            (song_dir / (name + EDIT_SUFFIX)).unlink(missing_ok=True)
    record["files"] = [f for f in record.get("files", []) if f not in added.get("files", [])]
    record["chart_backups"] = {n: b for n, b in record.get("chart_backups", {}).items() if n not in backups}
    if not record["chart_backups"]:
        del record["chart_backups"]
    del record["vocals"]
    _write_record(song_dir, record, record_name)
    charted = stemsplit.charted_from_mid(song_dir)  # its own chart is back: with a vocal part or not
    has_vocals = charted is not None and charted["vocals"] is True
    if finish:
        finish()
    with edit_state(staging) as state:
        e = state["songs"].get(str(source))
        if e:
            e.update(vocals_added=False, drums_added=False, needs_vocals=not has_vocals, revocal=has_vocals,
                     needs_drums=charted is not None and charted["drums"] is False, files=record["files"],
                     vocals_checked=None)


# ---------------------------------------------------------------- backing vocals in committed songs
# Songs that came with their own stems (status "stems") work the same way, with VOCALS_RECORD as the record.
# A committed song's vocals.ogg may hold backing vocals as well as the lead. The scan samples each
# one with the lead/backing model (stemsplit.probe_backing); move_backing() then splits the whole
# vocals.ogg, keeps the lead there and adds the backing vocals to song.ogg. The two files as they
# were are kept with BACKING_SUFFIX (not .ogg, or the game would play them too) and listed in the
# commit record, so undo_backing() puts them back and undoing the whole commit removes them.

BACKING_SUFFIX = ".prebacking"
BACKING_FILES = ("vocals.ogg", "song.ogg")
# "likely": in the scan's samples the backing vocals are within this many dB of the whole vocal stem,
# or close to it (within 10 dB) in at least this share of the sung seconds. On 43 test songs this
# matched full-song splits; songs well below it had at most faint harmonies or bleed.
BACKING_LIKELY_DB = -10.0
BACKING_LIKELY_SHARE = 0.3
# "possible": just under that. The samples are the loudest parts, where the lead can drown out backing
# vocals that show in a full split, so these are listed to listen to, never prepared on their own.
BACKING_POSSIBLE_DB = -13.0
_backing_scan = threading.Lock()
_backing_stop = threading.Event()
backing_progress = {}


def _committed_folder(staging, source, e=None):
    """(song folder, record, state entry) of a committed song, or one with its own stems, whose backing
    vocals can be moved."""
    e = load_state(staging)["songs"].get(str(source), {}) if e is None else e
    own = e.get("status") == "stems"
    if e.get("status") != "committed" and not own:
        raise ValueError("this song isn't committed")
    if e.get("kind") == "sng":
        raise ValueError("moving backing vocals isn't supported for .sng packages yet")
    song_dir = Path(e.get("folder") or source)  # CON songs live in the folder made from the CON
    record = _read_record(song_dir, _record_name(e))
    if record is None and not own:
        raise ValueError(f"{song_dir.name} has no commit record")
    record = record or {"note": "changed by yarg-stem-separator; the song came with its own stems"}
    ours = _song_stems(song_dir, record, e)
    official = stemsplit.official_chart(song_dir)
    if official:
        raise ValueError(f"charted by {official}: its backing vocals aren't split")
    missing = [n for n in BACKING_FILES if n not in ours or not (song_dir / n).is_file()]
    if missing:
        raise ValueError(f"{song_dir.name} has no {' or '.join(missing)}" + ("" if own else " from its commit"))
    return song_dir, record, e


def _song_stems(song_dir, record, e):
    """Names of the .ogg tracks that make up a song: from its commit, or all it came with."""
    names = ({*stemsplit.existing_stems(song_dir), "song.ogg"} if e.get("status") == "stems"
             else {*record.get("files", []), record.get("replaced")})
    return {n for n in names if n and Path(n).name == n and n.lower().endswith(".ogg") and (song_dir / n).is_file()}


def _own_stems_fields(song_dir, entry, packed):
    """State fields of a song with its own stems: whether its backing vocals can be moved, and, if they
    were moved before it was taken off the list, that they were."""
    record = _read_record(song_dir, VOCALS_RECORD) or {}
    fields = {"files": record.get("files", []),
              "can_backing": (not packed and all((song_dir / n).is_file() for n in BACKING_FILES)
                              and not stemsplit.official_chart(song_dir))}
    moved = record.get("backing")
    if moved and not ((entry or {}).get("backing") or {}).get("moved"):
        fields["backing"] = {"moved": moved["moved"], "moved_db": moved.get("moved_db"),
                             "edited": len(moved.get("edits") or []), "edits_kept": True}
    return fields


def _vocals_key(song_dir):
    st = (song_dir / "vocals.ogg").stat()
    return [st.st_size, st.st_mtime_ns]


def backing_verdict(probe):
    if probe["backing_db"] >= BACKING_LIKELY_DB or probe["backing_share"] >= BACKING_LIKELY_SHARE:
        return "likely"
    return "possible" if probe["backing_db"] >= BACKING_POSSIBLE_DB else "unlikely"


def _harmony(song_dir, known):
    """{"harmony": notes charted in the second harmony part, "harmony_key": the chart they were read from}.
    known: the song's earlier check; its chart is read again only when it changed."""
    chart = stemsplit.chart_file(song_dir)
    key = _chart_key(chart) if chart else None
    if "harmony" in known and known.get("harmony_key") == key:
        return {}
    try:
        mid = stemsplit.load_chart(song_dir)
    except Exception:  # an unreadable chart only loses the hint
        mid = None
    notes = sum(m.type == "note_on" and m.velocity > 0 and 36 <= m.note <= 84
                for t in (mid.tracks if mid else []) if t.name.strip().upper() == "HARM2" for m in t)
    return {"harmony": notes, "harmony_key": key}


def refresh_backing_verdicts(staging):
    """Work out the verdicts of committed songs again from their saved scores, without the model, so songs
    checked before "possible" existed are listed too. Songs that can't be split, or whose backing vocals
    were already moved, are never "possible". Returns how many songs are."""
    found, possible = {}, 0
    for source, e in load_state(staging)["songs"].items():
        b = e.get("backing") or {}
        if e.get("status") != "committed" or b.get("moved") or "backing_db" not in b:
            continue
        new = {"verdict": backing_verdict(b)}
        if new["verdict"] == "possible":
            try:
                song_dir, record, _ = _committed_folder(staging, source, e)
                if record.get("backing"):
                    raise ValueError("already moved")
                new.update(_harmony(song_dir, b))
                possible += 1
            except (ValueError, OSError):
                new["verdict"] = "unlikely"
        if any(b.get(k) != v for k, v in new.items()):
            found[source] = (b, new)
    if found:
        with edit_state(staging) as state:
            for source, (before, new) in found.items():
                e = state["songs"].get(source) or {}
                if e.get("status") == "committed" and e.get("backing") == before:  # not changed meanwhile
                    e["backing"].update(new)
    return possible


def scan_backing(staging, log=print):
    """Sample every committed song's vocals.ogg for backing vocals; results go in the state as "backing".

    A song is looked at again only when its vocals.ogg changes. Stops early when _backing_stop is set.
    Returns how many songs were checked, or None if a scan is already running."""
    if not _backing_scan.acquire(blocking=False):
        return None
    _backing_stop.clear()
    try:
        songs = []
        for source, e in load_state(staging)["songs"].items():
            if e.get("status") != "committed" or (e.get("backing") or {}).get("moved"):
                continue
            try:
                song_dir, _, _ = _committed_folder(staging, source, e)
            except (ValueError, OSError):
                continue
            if (e.get("backing") or {}).get("key") != _vocals_key(song_dir):
                songs.append((source, song_dir))
        backing_progress.update(job="scan", total=len(songs), done=0, likely=0, current=None, error=None, running=True)
        found = {}

        def save():
            with edit_state(staging) as state:
                for src, result in found.items():
                    if state["songs"].get(src, {}).get("status") == "committed":
                        state["songs"][src]["backing"] = result
            found.clear()

        for source, song_dir in songs:
            if _backing_stop.is_set():
                break
            backing_progress["current"] = song_dir.name
            try:
                key = _vocals_key(song_dir)
                vocals, sr = stemsplit.read_audio(song_dir / "vocals.ogg")
                probe = stemsplit.probe_backing(vocals, sr)
                probe.update(key=key, verdict=backing_verdict(probe), checked=_now())
                if probe["verdict"] == "possible":
                    probe.update(_harmony(song_dir, {}))
                backing_progress["likely"] += probe["verdict"] == "likely"
                found[source] = probe
            except Exception as ex:  # one unreadable song shouldn't stop the scan
                log(f"   backing check failed for {song_dir.name}: {ex}")
            backing_progress["done"] += 1
            if len(found) >= 5:
                save()
        save()
        return backing_progress["done"]
    except Exception as ex:
        backing_progress["error"] = str(ex)
        raise
    finally:
        stemsplit.unload_backing_model()
        backing_progress.update(running=False, current=None)
        _backing_scan.release()


def _link_or_copy(src, dst):
    """Hard-link a file into staging when it's on the same drive (no extra space), else copy it.

    A hard link is the song's own file: staged copies made this way are only read or deleted,
    never written in place (a staged folder is always removed and built again)."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def backing_folder_name(staging, song_dir, source):
    name = f"{song_dir.name} [backing]"
    m = stemsplit.read_manifest(Path(staging) / name)
    if (Path(staging) / name).exists() and (m is None or m.get("source") != str(source)):
        name = f"{song_dir.name} ~{hashlib.sha1(str(source).encode()).hexdigest()[:6]} [backing]"
    return name


def stage_backing(staging, source, log=print, keep_loaded=False):
    """Split a committed song's vocals.ogg into lead and backing vocals, staged for review (kind "backing").

    The staged folder holds the song's stems as they would be: vocals.ogg with the lead only and
    song.ogg with the backing vocals added (the other stems are linked or copied for listening),
    plus raw/vocals.ogg as it is now and raw/vocals_lead.ogg, raw/vocals_backing.ogg. Nothing in
    the song folder changes until commit_backing(). Returns the staged folder name.

    For a song whose backing vocals were already moved ("again"), the split starts from the kept
    vocals.ogg.prebacking and song.ogg.prebacking, with the edits saved at that commit, so it can
    be edited and committed again."""
    song_dir, record, e = _committed_folder(staging, source)
    again = bool(record.get("backing"))
    src = {n: song_dir / n for n in BACKING_FILES}
    if again:
        src = {n: song_dir / b for n, b in record["backing"].get("backups", {}).items() if n in BACKING_FILES
               and b == n + BACKING_SUFFIX}
        missing = [n + BACKING_SUFFIX for n in BACKING_FILES if n not in src or not src[n].is_file()]
        if missing:
            raise ValueError(f"the kept stems are missing in {song_dir.name}: {', '.join(missing)}")
    staging = Path(staging)
    folder = backing_folder_name(staging, song_dir, source)
    staged = staging / folder
    if staged.exists():
        shutil.rmtree(staged)
    (staged / "raw").mkdir(parents=True)
    try:
        log("reading the stems")
        stems = sorted(_song_stems(song_dir, record, e))
        audio, rates = {}, set()
        for n in stems:
            audio[Path(n).stem], sr = stemsplit.read_audio(src.get(n, song_dir / n))
            rates.add(sr)
        if len(rates) > 1:
            raise ValueError(f"the stems in {song_dir.name} have different sample rates")
        # A song's own stems can differ in length and channels: nothing may be cut off.
        frames, channels = max(map(len, audio.values())), max(x.shape[1] for x in audio.values())
        audio = {k: stemsplit.fit_length(v, frames, channels) for k, v in audio.items()}
        mix = sum(audio.values())
        log("splitting lead and backing vocals")
        lead, backing = stemsplit.split_backing(audio["vocals"], sr, keep_loaded=keep_loaded)
        log("writing the stems")
        new = {**audio, "vocals": lead, "song": audio["song"] + backing}
        for n in stems:
            name = Path(n).stem
            if name in ("vocals", "song"):
                stemsplit.write_ogg(staged / n, new[name], sr)
            else:
                _link_or_copy(song_dir / n, staged / n)
        _link_or_copy(src["vocals.ogg"], staged / "raw" / "vocals.ogg")
        (staged / "before").mkdir()
        _link_or_copy(src["song.ogg"], staged / BEFORE_SONG)  # for edits (see apply_backing_edits)
        stemsplit.write_ogg(staged / "raw" / f"{stemsplit.LEAD}.ogg", lead, sr)
        stemsplit.write_ogg(staged / "raw" / f"{stemsplit.BACKING}.ogg", backing, sr)
        backup = record.get("backup")
        if backup and Path(backup).name == backup and (song_dir / backup).is_file():
            original_file = "original" + Path(Path(backup).stem).suffix  # song.ogg.orig -> original.ogg
            _link_or_copy(song_dir / backup, staged / original_file)
        else:  # e.g. converted from a CON: the stems together are the song
            original_file = "original.ogg"
            stemsplit.write_ogg(staged / original_file, mix, sr)
        spans = stemsplit.chart_spans(song_dir) if stemsplit.chart_file(song_dir) else {}
        level = round(stemsplit.rms_db(backing) - stemsplit.rms_db(audio["vocals"]), 1)
        mix_db = stemsplit.rms_db(mix)
        report = {}
        for stem, (yarg, _, _) in stemsplit.STEM_MAP.items():
            if yarg not in new:
                report[stem] = {"file": yarg, "kept": False, "reason": f"no {yarg}.ogg in the song folder"}
                continue
            report[stem] = {"file": yarg, "kept": True, "level_db": round(stemsplit.rms_db(new[yarg]) - mix_db, 1)}
            if stem in spans:
                report[stem]["chart_coverage"] = stemsplit.coverage(stemsplit.activity(new[yarg], mix, sr), spans[stem])
        report["vocals"]["reason"] = "lead vocals only"
        flags = []
        if "vocals" in spans:
            before = stemsplit.coverage(stemsplit.activity(audio["vocals"], mix, sr), spans["vocals"])
            flags = stemsplit.lead_flags(before, report["vocals"].get("chart_coverage"))
        report["other"] = {"file": "song", "kept": True, "reason": f"song.ogg with the backing vocals added ({level} dB vs the vocal track)"}
        activity = {n: stemsplit.activity(x, mix, sr) for n, x in new.items()}
        activity.update({"raw/vocals": stemsplit.activity(audio["vocals"], mix, sr),
                         f"raw/{stemsplit.LEAD}": stemsplit.activity(lead, mix, sr),
                         f"raw/{stemsplit.BACKING}": stemsplit.activity(backing, mix, sr)})
        manifest = {"kind": "backing", "song": song_dir.name, "source": str(source), "song_dir": str(song_dir),
                    "chart_dir": str(song_dir), "stems": report,
                    "chart": {stemsplit.STEM_MAP[k][0]: v for k, v in spans.items()},
                    "activity": activity, "flags": flags, "original_file": original_file,
                    "backing_db": level, "backing_model": stemsplit.BACKING_MODEL, "staged_at": _now(),
                    "sha1": {n: _sha1(song_dir / n) for n in BACKING_FILES},  # as the folder is now
                    "again": again, "edits": clean_edits(record["backing"].get("edits")) if again else []}
        if again and manifest["edits"]:  # the staged files start as they were committed
            apply_backing_edits(staged, manifest)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return folder


# ---- editing which parts of the vocals count as lead or backing
# Edits are time ranges [start s, end s, mode] saved in the staged manifest. Each range decides
# where the model's lead and backing go there: "lead" (both to vocals.ogg), "backing" (both to
# song.ogg) or "swap" (the model's backing is the lead, and the other way round). Elsewhere the
# model's split stands. Lead + backing is the vocal stem, so the full mix never changes.
BEFORE_SONG = "before/song.ogg"  # song.ogg as it is in the song folder, without the backing vocals
EDIT_MODES = {"lead": (1.0, 1.0), "backing": (0.0, 0.0), "swap": (0.0, 1.0)}  # (lead, backing) shares in vocals.ogg
EDIT_FADE = 0.03  # seconds of crossfade at each edit's edges


def clean_edits(edits, duration=None):
    """Validated, sorted, non-overlapping [[start, end, mode], ...] (later ranges win where they overlap)."""
    out = []
    for item in edits or []:
        a, b, mode = float(item[0]), float(item[1]), str(item[2])
        if mode not in EDIT_MODES:
            raise ValueError(f"unknown edit: {mode}")
        a, b = max(0.0, min(a, b)), max(a, b)
        if duration is not None:
            b = min(b, duration)
        if b - a < 0.01:
            continue
        cut = []
        for c, d, m in out:  # the new range replaces what it covers
            if d <= a or c >= b:
                cut.append([c, d, m])
            else:
                if c < a:
                    cut.append([c, a, m])
                if d > b:
                    cut.append([b, d, m])
        out = sorted(cut + [[a, b, mode]])
    merged = []
    for c, d, m in out:
        if merged and merged[-1][2] == m and c - merged[-1][1] < 1e-6:
            merged[-1][1] = d
        else:
            merged.append([c, d, m])
    return [[round(c, 3), round(d, 3), m] for c, d, m in merged]


def edit_curves(edits, frames, sr):
    """Per-sample (lead share, backing share) in vocals.ogg, shaped [frames, 1], with short crossfades."""
    lead = np.ones(frames, dtype=np.float32)
    back = np.zeros(frames, dtype=np.float32)
    for a, b, mode in edits:
        i, j = int(a * sr), min(frames, int(b * sr))
        lead[i:j], back[i:j] = EDIT_MODES[mode]
    n = int(EDIT_FADE * sr)
    if n > 1 and edits:
        lead, back = _smooth(lead, n), _smooth(back, n)
    return lead[:, None], back[:, None]


def _smooth(x, n):
    """Centred moving average over n samples (turns each step into a linear crossfade)."""
    c = np.concatenate([[0.0], np.cumsum(np.pad(x.astype(np.float64), (n // 2, n - n // 2 - 1), mode="edge"))])
    return ((c[n:] - c[:-n]) / n).astype(np.float32)


def save_backing_edits(staging, folder, edits):
    staged = Path(staging) / folder
    m = stemsplit.read_manifest(staged)
    if not backing_variant_editable(staged, m):
        staged, m = _staged_backing(staging, folder)
    m["edits"] = clean_edits(edits)
    (staged / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m["edits"]


def backing_variant_editable(staged, m):
    """True for a variant of a new split whose vocals are exactly the model's lead and backing."""
    return bool(m and m.get("kind") == "split" and m.get("backing_model") and (staged / BEFORE_SONG).exists()
                and m.get("song_gate_db") is None and "vocals" not in m.get("fill", []))


def apply_backing_edits(staged, m):
    """Rebuild the staged vocals.ogg and song.ogg from the model's lead/backing and the edits."""
    raw = staged / "raw" if (staged / "raw").exists() else staged.parent / m["raw_from"] / "raw"
    before = staged / BEFORE_SONG if (staged / BEFORE_SONG).exists() else Path(m["song_dir"]) / "song.ogg"
    if before != staged / BEFORE_SONG and (m.get("again") or _sha1(before) != m["sha1"]["song.ogg"]):
        raise ValueError("song.ogg changed since this was prepared; discard it and prepare it again")
    song, sr = stemsplit.read_audio(before)
    lead = stemsplit.read_audio(raw / f"{stemsplit.LEAD}.ogg")[0]
    frames, channels = max(len(song), len(lead)), max(song.shape[1], lead.shape[1])
    song, lead = (stemsplit.fit_length(x, frames, channels) for x in (song, lead))
    back = stemsplit.fit_length(stemsplit.read_audio(raw / f"{stemsplit.BACKING}.ogg")[0], frames, channels)
    a, b = edit_curves(m.get("edits") or [], frames, sr)
    stemsplit.write_ogg(staged / "vocals.ogg", lead * a + back * b, sr)
    stemsplit.write_ogg(staged / "song.ogg", song + lead * (1 - a) + back * (1 - b), sr)


def _staged_backing(staging, folder):
    staged = Path(staging) / folder
    m = stemsplit.read_manifest(staged)
    if not m or m.get("kind") != "backing":
        raise ValueError("not a staged backing-vocals split")
    return staged, m


def commit_backing(staging, folder):
    """Write a staged backing-vocals split into its song folder (vocals.ogg and song.ogg only).

    The first time, the folder's vocals.ogg and song.ogg are kept as .prebacking; for a split
    prepared again they are simply replaced, and the .prebacking originals stay as they are."""
    staged, m = _staged_backing(staging, folder)
    source, again = m["source"], bool(m.get("again"))
    song_dir, record, e = _committed_folder(staging, source)
    if bool(record.get("backing")) != again:
        raise ValueError("the backing vocals were moved or put back since this was prepared; discard it and prepare it again")
    changed = [n for n in BACKING_FILES if _sha1(song_dir / n) != m["sha1"][n]]
    if changed:
        raise ValueError(f"{' and '.join(changed)} changed since this was prepared; discard it and prepare it again")
    backups = {n: n + BACKING_SUFFIX for n in BACKING_FILES}
    if again:
        missing = [b for b in backups.values() if not (song_dir / b).is_file()]
        if missing:
            raise ValueError(f"the kept stems are missing in {song_dir.name}: {', '.join(missing)}")
    else:
        clash = [b for b in backups.values() if (song_dir / b).exists()]
        if clash:
            raise ValueError(f"{song_dir.name} already has {', '.join(clash)}; move it out of the way first")
    if m.get("edits") or again:  # an "again" split always rebuilds: its edits may all have been removed
        apply_backing_edits(staged, m)
    tmp = []
    try:
        for name in BACKING_FILES:
            shutil.copy2(staged / name, song_dir / (name + TMP_SUFFIX))
            tmp.append(name)
        if not again:
            for name in BACKING_FILES:
                os.replace(song_dir / name, song_dir / backups[name])
    except Exception:
        for name in BACKING_FILES:  # put back whatever was already renamed
            if (song_dir / backups[name]).exists() and not (song_dir / name).exists():
                os.replace(song_dir / backups[name], song_dir / name)
        for name in tmp:
            (song_dir / (name + TMP_SUFFIX)).unlink(missing_ok=True)
        raise
    for name in tmp:
        os.replace(song_dir / (name + TMP_SUFFIX), song_dir / name)
    record["backing"] = {**(record.get("backing") or {}), "moved": _now(), "model": m.get("backing_model"),
                         "moved_db": m.get("backing_db"), "backups": backups, "edits": m.get("edits") or []}
    record["files"] = record.get("files", []) + [b for b in backups.values() if b not in record.get("files", [])]
    _write_record(song_dir, record, _record_name(e))
    with edit_state(staging) as state:
        entry = state["songs"].get(str(source))
        if entry:
            entry["backing"] = {**(entry.get("backing") or {}), "moved": record["backing"]["moved"],
                                "moved_db": m.get("backing_db"), "edited": len(m.get("edits") or []),
                                "edits_kept": True}  # the record keeps them, for editing again
            entry["files"] = record["files"]
    shutil.rmtree(staged, ignore_errors=True)
    return record


def ensure_backing_before(staging, folder):
    """Splits prepared before edits existed have no before/song.ogg: link it in if song.ogg is unchanged."""
    staged, m = _staged_backing(staging, folder)
    if (staged / BEFORE_SONG).exists():
        return True
    if m.get("again"):  # always made with before/song.ogg
        return False
    src = Path(m["song_dir"]) / "song.ogg"
    if not src.is_file() or _sha1(src) != m["sha1"]["song.ogg"]:
        return False
    (staged / "before").mkdir(exist_ok=True)
    _link_or_copy(src, staged / BEFORE_SONG)
    return True


def discard_backing(staging, folder):
    staged, _ = _staged_backing(staging, folder)
    shutil.rmtree(staged)


def move_backing(staging, source, log=print):
    """Split a committed song's vocals.ogg and commit it straight away (no review)."""
    if _backing_scan.locked():
        raise ValueError("a backing-vocals job is running; stop it or let it finish first")
    if _committed_folder(staging, source)[1].get("backing"):
        raise ValueError("the backing vocals were already moved for this song")
    return commit_backing(staging, stage_backing(staging, source, log))


def prepare_backing(staging, log=print, again=False):
    """Stage a backing-vocals split for review for every committed song the scan found likely to have
    backing vocals (not moved, nothing staged yet); with again, for every song whose backing vocals
    were moved, to edit them again. Stops early when _backing_stop is set.
    Returns how many were prepared, or None if a backing-vocals job is already running."""
    if not _backing_scan.acquire(blocking=False):
        return None
    _backing_stop.clear()
    try:
        staged = {m["source"] for m in staged_folders(staging, kinds=("backing",)).values()}
        committed = [(s, e) for s, e in load_state(staging)["songs"].items()
                     if e.get("status") == "committed" and s not in staged]
        if again:
            songs = sorted(((s, e) for s, e in committed if (e.get("backing") or {}).get("moved")),
                           key=lambda se: (bool(se[1]["backing"].get("edited")), (se[1].get("name") or "").lower()))
        else:
            songs = sorted(((s, e) for s, e in committed if (e.get("backing") or {}).get("verdict") == "likely"
                            and not e["backing"].get("moved")),
                           key=lambda se: -se[1]["backing"].get("backing_db", -99))
        backing_progress.update(job="prepare-again" if again else "prepare", total=len(songs), done=0, prepared=0, current=None, error=None,
                                failed=[], running=True)
        for source, e in songs:
            if _backing_stop.is_set():
                break
            backing_progress["current"] = e.get("name") or Path(source).name
            try:
                stage_backing(staging, source, log=lambda m: None, keep_loaded=True)
                backing_progress["prepared"] += 1
            except Exception as ex:  # one song shouldn't stop the rest
                log(f"   could not prepare backing vocals for {Path(source).name}: {ex}")
                backing_progress["failed"].append(f"{e.get('name') or Path(source).name}: {ex}")
            backing_progress["done"] += 1
        return backing_progress["prepared"]
    except Exception as ex:
        backing_progress["error"] = str(ex)
        raise
    finally:
        stemsplit.unload_backing_model()
        backing_progress.update(running=False, current=None)
        _backing_scan.release()


def prepare_one_backing(staging, source, log=print):
    """Stage a backing-vocals split for one committed song or song with its own stems (again, if its backing was moved)."""
    if not _backing_scan.acquire(blocking=False):
        raise ValueError("a backing-vocals job is running; stop it or let it finish first")
    try:
        return stage_backing(staging, source, log)
    finally:
        _backing_scan.release()


def commit_all_backing(staging):
    """Commit every staged backing-vocals split that isn't flagged (or prepared again: those are for listening).
    Returns (committed song names, errors)."""
    committed, errors = [], []
    for folder, m in staged_folders(staging, kinds=("backing",)).items():
        if m.get("again") or (m.get("flags") and not m.get("edits")):
            continue
        try:
            commit_backing(staging, folder)
            committed.append(m.get("song", folder))
        except (ValueError, OSError) as ex:
            errors.append(f"{m.get('song', folder)}: {ex}")
    return committed, errors


def undo_backing(staging, source):
    """Put a committed song's vocals.ogg and song.ogg back as they were before move_backing()."""
    e = load_state(staging)["songs"].get(str(source), {})
    song_dir = Path(e.get("folder") or source)
    record = _read_record(song_dir, _record_name(e)) or {}
    moved = record.get("backing")
    if not moved:
        raise ValueError("the backing vocals weren't moved for this song")
    backups = {n: b for n, b in moved.get("backups", {}).items() if n in BACKING_FILES and b == n + BACKING_SUFFIX}
    missing = [b for b in backups.values() if not (song_dir / b).is_file()]
    if missing:
        raise ValueError(f"the saved stems are missing in {song_dir.name}: {', '.join(missing)}")
    for name, bak in backups.items():
        os.replace(song_dir / bak, song_dir / name)
    record["files"] = [f for f in record.get("files", []) if f not in backups.values()]
    del record["backing"]
    _write_record(song_dir, record, _record_name(e))
    with edit_state(staging) as state:
        entry = state["songs"].get(str(source))
        if entry:
            b = {k: v for k, v in (entry.get("backing") or {}).items() if k not in ("moved", "moved_db")}
            if b.get("key"):
                b["key"] = _vocals_key(song_dir)  # the same vocals.ogg as when it was checked
            entry["backing"] = b
            entry["files"] = record["files"]


def skip(staging, source):
    """Reject a staged split; for a committed song split again, keep the stems it has."""
    with edit_state(staging) as state:
        if state["songs"].get(str(source), {}).get("resplit"):
            e = state["songs"][str(source)]
            e.update(status="committed", staged=None, resplit=None, backing=(e.get("backing") or {}).get("before_resplit"))
        else:
            set_song(state, source, status="skipped", staged=None)
    _remove_staged(staging, source)


def requeue(staging, source):
    """Un-skip or retry: the next queue run will split it again."""
    with edit_state(staging) as state:
        set_song(state, source, status="pending", error=None)


# ---------------------------------------------------------------- one song folder, opened on its own

def _chart_key(chart):
    """What vocals_checked holds, so a chart is only read again when it changes."""
    st = chart.stat()
    return [chart.name, st.st_size, st.st_mtime_ns]


def inspect_folder(staging, path):
    """Say what can be done for one song folder or .sng, and register it so the page can show it.

    path: a song folder, a .sng, or a folder holding a single .sng.
    Returns {"source", "name", "action", "message"}; action is
      "split"   it has a single song audio file and no stems: it can be split now
      "vocals"  it has stems with a vocals track but no vocal part: its vocals can be charted
                from that track (status "stems")
      "retry"   its stems and vocals were done already (here or not): "retry" says which can be
                done again, {"split": its stems can be split again (committed here), "vocals": its
                vocals can be charted again from its vocals track, "backing": it came with its own
                stems, and its backing vocals can be split from the lead}
      "open"    it's already tracked here (being reviewed, ...): open its page
      "none"    nothing to do, with the reason"""
    info = _inspect_folder(staging, path)
    if info["action"] == "none":  # e.g. its vocals were charted elsewhere since: stop listing it
        with edit_state(staging) as state:
            if state["songs"].get(info["source"], {}).get("status") == "stems":
                del state["songs"][info["source"]]
    return info


def _is_song_dir(folder):
    return bool(stemsplit.chart_file(folder) or stemsplit.song_audio(folder) or stemsplit.existing_stems(folder))


def _inspect_folder(staging, path):
    target = Path(str(path or "")).expanduser()
    if not str(path or "").strip() or not target.exists():
        raise ValueError(f"not a folder: {path}")
    target = target.resolve()
    if target.is_dir() and not _is_song_dir(target):
        sngs = sorted(p for p in target.iterdir() if p.is_file() and is_sng(p))
        if len(sngs) > 1:
            raise ValueError(f"{target.name} holds {len(sngs)} .sng files; pick one of them")
        if sngs:
            target = sngs[0]
    source = str(target)
    entry = load_state(staging)["songs"].get(source)
    tag = {}  # what a .sng's state entry needs as well
    if target.is_file():
        if not is_sng(target) or not sngfile.looks_like_sng(target):
            raise ValueError(f"{target.name} isn't a song folder or a .sng file")
        tag = {"kind": "sng", "name": target.stem}
        work = sng_work_dir(staging, source)
        # a .sng being reviewed was split from its work folder; anything else is unpacked afresh
        reuse = (entry or {}).get("status") == "split" and work.is_dir()
        song_dir = work if reuse else _sng_unpack(staging, source)
    else:
        song_dir = target
    chart = stemsplit.chart_file(song_dir)
    audio = stemsplit.song_audio(song_dir)
    stems = stemsplit.existing_stems(song_dir)
    if chart is None and audio is None and not stems:
        if tag:
            raise ValueError(f"{target.name} holds no chart or song audio")
        subs = sum(1 for p in song_dir.iterdir() if p.is_dir() and stemsplit.chart_file(p))
        raise ValueError(f"{song_dir.name} isn't a song folder (no notes.mid, notes.chart, song audio or .sng)"
                         + (f"; it holds {subs} song folder{'s' if subs != 1 else ''}, pick one of those" if subs else ""))
    out = {"source": source, "name": tag.get("name", song_dir.name)}
    record = _read_record(song_dir)
    if entry is None and record and record.get("con"):  # a folder made from a CON: tracked as the CON
        source, entry = next(((k, e) for k, e in load_state(staging)["songs"].items()
                              if e.get("folder") == str(target)), (source, None))
        out = {"source": source, "name": (entry or {}).get("name", song_dir.name)}
    if entry is None and record and not record.get("con"):  # committed here, but the state was lost
        with edit_state(staging) as state:
            entry = set_song(state, source, status="committed", variant=record.get("variant"),
                             files=record.get("files", []), vocals_added="vocals" in parts_added(record),
                             drums_added="drums" in parts_added(record), **tag)
    status = (entry or {}).get("status")
    official = stemsplit.official_chart(song_dir) if audio and not stems else None
    if official and status not in ("split", "committed"):
        return {**out, "action": "none", "message": f"This song was charted by {official}, so it isn't split."}
    charted = stemsplit.charted_from_mid(song_dir) if chart else None
    no_vocal_part = charted is not None and charted["vocals"] is False
    vocals_track = next((p for p in sorted(song_dir.iterdir()) if p.stem.lower() == "vocals"
                         and p.suffix.lower() in stemsplit.AUDIO_EXTS), None)
    has_vocals_track = vocals_track is not None
    in_sng = (" It's a .sng package: committing rewrites it with the changes, keeping the originals inside it "
              "so they can be undone.") if tag else ""

    if status == "split":
        return {**out, "action": "open", "message": "This song is split and waiting for your review."}
    has_vocal_part = charted is not None and charted["vocals"] is True
    vocals_staged = next(iter(staged_folders(staging, source, kinds=("vocals",))), None)
    again = (" Charting them again replaces the vocal part it has once you commit; the song's own chart is "
             "kept as .orig, so you can still take the vocals back out.")
    if status == "committed":
        if no_vocal_part and has_vocals_track and record and not record.get("vocals"):
            with edit_state(staging) as state:  # don't wait for the background check
                state["songs"][source].update(needs_vocals=True, vocals_checked=_chart_key(chart))
        if vocals_staged:
            return {**out, "action": "open", "message": "Its vocals are charted and waiting for you to commit them."}
        retry = {"split": entry.get("kind") != "con", "vocals": has_vocals_track and has_vocal_part}
        if retry["vocals"]:
            with edit_state(staging) as state:
                state["songs"][source].update(revocal=True)
        if not any(retry.values()):
            return {**out, "action": "open", "message": "This song was split and committed here."}
        return {**out, "action": "retry", "retry": retry, "message": "This song was split and committed here."
                + (" Splitting it again starts from the original song audio; committing the new split replaces the "
                   "stems it has now, and skipping it keeps them." if retry["split"] else
                   " It was converted from a CON file: to split it again, undo its commit on its page.")
                + (f" Its vocals can be charted again from {vocals_track.name}." + again if retry["vocals"] else "")}

    if stems:
        own = f"It came with its own stems ({', '.join(stems)}), so there's no split of this program's to do again."
        fields = _own_stems_fields(song_dir, entry, bool(tag))
        backing = (" Its backing vocals can be split from the lead and moved from vocals.ogg into song.ogg."
                   if fields["can_backing"] else "")
        vocal_record = _read_record(song_dir, VOCALS_RECORD)
        if status == "stems" and vocals_staged:
            return {**out, "action": "open", "message": "Its vocals are charted and waiting for you to commit them."}
        if vocal_record and vocal_record.get("vocals"):
            with edit_state(staging) as state:
                set_song(state, source, status="stems", needs_vocals=False, vocals_added=True, revocal=has_vocals_track,
                         **fields, **tag)
            if not has_vocals_track:
                return {**out, "action": "open", "message": "Its vocals were charted here earlier."}
            return {**out, "action": "retry", "retry": {"split": False, "vocals": True, "backing": fields["can_backing"]},
                    "message": f"Its vocals were charted here earlier. {own}{backing} Its vocals can be charted again from "
                               f"{vocals_track.name}." + again + in_sng}
        if chart is None:
            return {**out, "action": "none", "message": f"It already has stems ({', '.join(stems)}) but no notes.mid "
                    "or notes.chart, so there's nothing to chart the vocals into."}
        if has_vocal_part and has_vocals_track:
            with edit_state(staging) as state:
                set_song(state, source, status="stems", needs_vocals=False, vocals_added=False, revocal=True,
                         vocals_checked=_chart_key(chart), chart_file=chart.name, **fields, **tag)
            return {**out, "action": "retry", "retry": {"split": False, "vocals": True, "backing": fields["can_backing"]},
                    "message": f"Its chart already has vocals. {own}{backing} Its vocals can be charted again from "
                               f"{vocals_track.name}." + again + in_sng}
        if not no_vocal_part:
            return {**out, "action": "none", "message": f"Nothing to do: it already has stems ({', '.join(stems)}) "
                    "and its chart has vocals, but no vocals track to chart them again from."}
        if not has_vocals_track:
            return {**out, "action": "none", "message": f"It already has stems ({', '.join(stems)}) but no vocals track "
                    "to chart the vocals from, and songs that already have stems aren't split again."}
        with edit_state(staging) as state:
            set_song(state, source, status="stems", needs_vocals=True, vocals_added=False,
                     vocals_checked=_chart_key(chart), chart_file=chart.name, **fields, **tag)
        return {**out, "action": "vocals", "message": f"It has its own stems ({', '.join(stems)}), but no vocal part "
                f"is charted. Its vocals can be charted from {vocals_track.name}; that leaves the audio files as they are." + backing + in_sng}

    if audio is None:
        return {**out, "action": "none", "message": "It has a chart but no song audio (song.ogg, .opus, .mp3 or .wav)."}
    if chart is None and not (song_dir / "song.ini").exists():
        return {**out, "action": "none", "message": "It has song audio but no notes.mid, notes.chart or song.ini."}
    if list(song_dir.glob("song.*.orig")):
        return {**out, "action": "none", "message": "It has a song.*.orig backup from an earlier split; tidy that up first."}
    why = {"skipped": "You skipped it earlier. ", "failed": "Splitting it failed before. ",
           "pending": "It's waiting in the queue. "}.get(status, "")
    return {**out, "action": "split", "message": why + "It has a single song audio file and no stems yet, so it can be "
            "split." + (" Its chart has no vocal part: after splitting, you can chart the vocals from lyrics." if no_vocal_part else "")
            + in_sng}


def split_folder(staging, path, model=stemsplit.DEFAULT_MODEL, auto_variants=True, log=print, auto_backing=True,
                 auto_drums=True):
    """Split one song folder or .sng now (opened on its own, it needn't be under a library folder)."""
    info = inspect_folder(staging, path)
    if info["action"] != "split":
        raise ValueError(info["message"])
    song_dir = Path(info["source"])
    tag = {"kind": "sng", "name": song_dir.stem} if is_sng(song_dir) else {}
    with edit_state(staging) as state:
        set_song(state, song_dir, status="pending", error=None, **tag)
    split_one(staging, song_dir, model, auto_variants, log, auto_backing, auto_drums)
    return info["source"]


def forget(staging, source):
    """Stop listing a song opened on its own (status "stems"). Its folder isn't touched: vocals committed to it
    and backing vocals moved stay, with their record, so opening it again finds them."""
    entry = load_state(staging)["songs"].get(str(source), {})
    if entry.get("status") != "stems":
        raise ValueError("only songs opened on their own can be removed from the list")
    _remove_staged(staging, source)
    with edit_state(staging) as state:
        state["songs"].pop(str(source), None)
