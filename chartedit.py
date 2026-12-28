"""Chart editor: load and save the drum and vocal parts of a chart, for the editor page (/editor).

A target is what's being edited:
  a staged folder's name   a split or vocal chart waiting for review with a generated part; saving
                           changes the staged chart, so committing the song writes the edited one
  a song from the library  a committed song or one opened on its own (a folder or .sng); saving writes
                           its notes.mid, after keeping the chart as it was as notes.mid.preedit
  any song folder          with a notes.mid, saved the same way

Drums: {difficulty: [[tick, lane], ...]} with drums.py's lanes (0 kick, 1 snare, 2-4 cymbals,
5-7 toms, 8 double kick), plus overdrive phrases and fills as [start, end] ticks.
Vocals: notes [start, end, pitch, lyric] and phrases [start, end], in ticks. A lyric "+" continues the
word before it on a new pitch, a trailing "-" joins a syllable to the next one, "#" marks speech.

Everything else in the chart is left exactly as it was.
"""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

import chartdoctor
import chartfile
import drums
import library
import stemsplit

PARTS = {"drums": "PART DRUMS", "vocals": "PART VOCALS"}
SUFFIX = library.EDIT_SUFFIX
PHRASES = (105, 106)  # phrase markers (106 is the second player's)
OVERDRIVE = 116
VOCAL_NOTES = range(36, 85)
TRACK_ORDER = ("drums", "drums_1", "drums_2", "drums_3", "drums_4", "vocals", "vocals_1", "vocals_2", "guitar", "rhythm",
               "bass", "keys", "song", "crowd")


# ---------------------------------------------------------------- what's being edited

class Target:
    """Where a chart being edited is, and where its audio is."""

    def __init__(self, staging, name, fresh=False):
        self.staging, self.name = Path(staging), str(name or "")
        self.source, self.staged, self.finish = None, None, None
        if not self.name:
            raise ValueError("no song given")
        m = None
        if Path(self.name).name == self.name:
            m = stemsplit.read_manifest(self.staging / self.name)
        if m:
            self._staged(m)
            return
        entry = library.load_state(staging)["songs"].get(self.name)
        if entry and entry.get("status") in ("committed", "stems"):
            self.source = self.name
            self.title = entry.get("name") or Path(self.name).stem
            if entry.get("kind") == "sng" and fresh:
                self.dir, self.finish = library._sng_open_for_change(staging, self.name)
            else:
                self.dir = Path(library._song_folder(staging, self.name, entry))
        elif library.is_sng(self.name):
            raise ValueError("open this .sng on the review page first")
        else:
            self.dir = Path(self.name).resolve()
            self.title = self.dir.name
        self.audio = self.dir
        if not (self.dir / "notes.mid").is_file():
            raise ValueError("this song has no notes.mid to edit" + (
                " (a notes.chart can't hold pro drums or vocals the way notes.mid does)"
                if (self.dir / "notes.chart").exists() else ""))

    def _staged(self, m):
        self.staged, self.manifest = self.staging / self.name, m
        if not library._chart_parts(m):
            raise ValueError("this split's chart is the song's own: commit it first, then edit its chart")
        self.dir, self.audio = Path(m["chart_dir"]), self.staged
        self.title, self.source = m["song"], m["source"]
        if not (self.dir / "notes.mid").is_file():
            raise ValueError("the generated chart is missing; chart the vocals or drums again")

    def tracks(self):
        """{track: audio file} to listen to; a split's raw drums and vocals where it has them."""
        found = {p.stem.lower(): p for p in sorted(self.audio.iterdir())
                 if p.suffix.lower() in stemsplit.AUDIO_EXTS and p.stem.lower() in TRACK_ORDER}
        return {n: found[n] for n in TRACK_ORDER if n in found}

    def midi(self):
        import mido
        return mido.MidiFile(str(self.dir / "notes.mid"), clip=True)

    def version(self):
        return hashlib.sha1((self.dir / "notes.mid").read_bytes()).hexdigest()


def _track(mid, part):
    return next((t for t in mid.tracks if t.name.strip().upper() == PARTS[part]), None)


# ---------------------------------------------------------------- reading

def _held(track):
    """Every note of a track as (start, end, note, velocity)."""
    held, out = {}, []
    for t, m in chartdoctor._absolute(track):
        if m.type == "note_on" and m.velocity:
            held.setdefault(m.note, (t, m.velocity))
        elif m.type in ("note_on", "note_off") and m.note in held:
            a, v = held.pop(m.note)
            out.append((a, t, m.note, v))
    return sorted(out)


def _disco(track):
    """Ticks where a disco flip starts or ends, as [(tick, on)]: while on, Rock Band charts swap the red
    and yellow lanes for players without cymbals, and the game swaps them back for pro drums."""
    out = []
    for t, m in chartdoctor._absolute(track):
        g = re.match(r"\[?mix[ _](\d)[ _]drums\d(\w*)\]?", getattr(m, "text", "") or "") if m.is_meta else None
        if g:
            out.append((t, int(g.group(1)), g.group(2) == "d"))
    return out


def _flipped(disco, difficulty, tick):
    on = False
    for t, d, v in disco:
        if t > tick:
            break
        if d == difficulty:
            on = v
    return on


def read_drums(track):
    notes, disco = _held(track), _disco(track)
    toms = {n: [(a, b) for a, b, k, _ in notes if k == n] for n in (110, 111, 112)}
    out = {d: [] for d in range(4)}
    for a, _, n, _ in notes:
        if n == drums.DOUBLE_KICK:
            out[3].append([a, drums.KICK2])
            continue
        for d, base in chartfile.GEM_BASE.items():
            if not base <= n <= base + 4:
                continue
            k = n - base
            if k >= 2:
                tom = any(s <= a < max(e, s + 1) for s, e in toms[108 + k])
                k = (drums.YT if tom else drums.YC) + k - 2
            if _flipped(disco, d, a):
                k = {drums.SNARE: drums.YC, drums.YC: drums.SNARE}.get(k, k)
            out[d].append([a, k])
    return {"difficulties": {d: sorted(n) for d, n in out.items()},
            "overdrive": [[a, b] for a, b, n, _ in notes if n == OVERDRIVE],
            "fills": sorted({(a, b) for a, b, n, _ in notes if n == 120})}


def read_vocals(track):
    lyrics = {}
    for t, m in chartdoctor._absolute(track):
        if m.type in ("lyrics", "text") and not m.text.lstrip().startswith("["):
            lyrics[t] = m.text
    held = _held(track)
    return {"notes": [[a, b, n, lyrics.get(a, "").strip()] for a, b, n, _ in held if n in VOCAL_NOTES],
            "phrases": sorted({(a, b) for a, b, n, _ in held if n in PHRASES}),
            "overdrive": [[a, b] for a, b, n, _ in held if n == OVERDRIVE]}


def load(staging, name):
    """Everything the editor page needs about a song: its tempo map, parts and audio files."""
    target = Target(staging, name)
    mid = target.midi()
    tempos, sigs = chartdoctor.tempo_map(mid)
    end = max(sum(m.time for m in t) for t in mid.tracks)
    ini = chartfile.ini_values(target.dir / "song.ini")
    parts = {}
    for part, read in (("drums", read_drums), ("vocals", read_vocals)):
        tr = _track(mid, part)
        if tr is not None:
            found = read(tr)
            if found.get("notes") or any(found.get("difficulties", {}).values()):
                parts[part] = found
    try:
        delay = float(ini.get("delay", 0) or 0)
    except ValueError:
        delay = 0.0
    m = target.manifest if target.staged else {}
    return {"target": target.name, "title": " - ".join(x for x in (ini.get("artist"), ini.get("name")) if x) or target.title,
            "staged": bool(target.staged), "source": target.source, "tpb": mid.ticks_per_beat, "tempos": tempos,
            "time_signatures": sigs, "end_tick": end, "duration": chartdoctor.seconds(end, tempos, mid.ticks_per_beat),
            "delay": delay / 1000, "parts": parts, "version": target.version(),
            "charted_here": _charted_here(target), "tracks": list(target.tracks()), "generated": library._chart_parts(m) if m else [],
            "has_backup": (target.dir / ("notes.mid" + SUFFIX)).exists(),
            "harmonies": any(t.name.strip().upper().startswith("HARM") and len(t) > 10 for t in mid.tracks)}


def _charted_here(target):
    """True when the vocals were charted from pasted lyrics here."""
    if target.staged:
        return bool(target.manifest.get("vocals_chart"))
    return bool((library.load_state(target.staging)["songs"].get(target.source or "") or {}).get("lyrics"))


def audio_file(staging, name, track):
    target = Target(staging, name)
    path = target.tracks().get(track)
    if path is None:
        raise ValueError("unknown audio track")
    return path


# ---------------------------------------------------------------- writing

def _ints(row, n):
    return [int(x) for x in row[:n]]


def check_drums(data):
    """Validated drums from the page: hits sorted and unique, and nothing a game can't show."""
    out = {}
    for d in range(4):
        rows = (data.get("difficulties") or {}).get(str(d), (data.get("difficulties") or {}).get(d)) or []
        hits = sorted({tuple(_ints(r, 2)) for r in rows})
        if any(t < 0 or not 0 <= k <= drums.KICK2 for t, k in hits):
            raise ValueError("a drum note is outside the chart")
        out[d] = hits
    cymbal_or_tom = {}  # one marker says which for every difficulty at once: Expert's choice wins
    for d in (3, 2, 1, 0):
        fixed = []
        for t, k in out[d]:
            if drums.YC <= k <= drums.GT:
                color = drums.COLOR[k]
                tom = cymbal_or_tom.setdefault((t, color), k >= drums.YT)
                k = color + (3 if tom else 0)
            fixed.append((t, k))
        out[d] = sorted(set(fixed))
    spans = {key: sorted((a, b) for a, b in (_ints(r, 2) for r in data.get(key) or []) if 0 <= a < b)
             for key in ("overdrive", "fills")}
    return out, spans["overdrive"], spans["fills"]


def _latin1(text):
    import vocals
    return vocals.latin1(text)


def check_vocals(data):
    notes = []
    for r in sorted(data.get("notes") or [], key=lambda r: int(r[0])):
        a, b, pitch = _ints(r, 3)
        text = _latin1(" ".join(str(r[3] or "").split())) or "+"
        if a < 0 or b <= a or pitch not in VOCAL_NOTES:
            raise ValueError("a vocal note is outside the chart or the range games can show")
        if notes and a <= notes[-1][0]:
            raise ValueError("two vocal notes start at the same place")
        if notes and notes[-1][1] > a:  # sung one at a time: the earlier note gives way
            notes[-1][1] = a
        notes.append([a, b, pitch, text])
    phrases = []
    for a, b in sorted(_ints(r, 2) for r in data.get("phrases") or []):
        if phrases and a < phrases[-1][1]:
            a = phrases[-1][1]
        if 0 <= a < b:
            phrases.append([a, b])
    loose = [n for n in notes if not any(a <= n[0] < b for a, b in phrases)]
    if loose:
        raise ValueError(f"{len(loose)} vocal note{'s are' if len(loose) > 1 else ' is'} outside every phrase, where games ignore them")
    for n in notes:  # a note may not run past its phrase
        p = next(p for p in phrases if p[0] <= n[0] < p[1])
        p[1] = max(p[1], n[1])
    for p, q in zip(phrases, phrases[1:]):
        if p[1] > q[0]:
            p[1] = q[0]
    overdrive = sorted([a, b] for a, b in (_ints(r, 2) for r in data.get("overdrive") or []) if 0 <= a < b)
    return notes, phrases, overdrive


def _rebuild(track, name, drop, notes, texts=(), drop_text=lambda t, m: False):
    """track with the notes in drop replaced by notes [(start, end, note)], and texts [(tick, lyric)] added;
    its other notes and events stay. A note that was there before keeps its velocity (accents and ghost notes)."""
    import mido
    before = {(a, n): (b, v) for a, b, n, v in _held(track)} if track is not None else {}
    events = chartdoctor._absolute(track) if track is not None else []
    end = events[-1][0] if events else 0
    ev = []
    for i, (t, m) in enumerate(events):
        if m.type in ("end_of_track", "track_name") or (m.type in ("note_on", "note_off") and m.note in drop) or drop_text(t, m):
            continue
        off = m.type == "note_off" or (m.type == "note_on" and not m.velocity)
        ev.append((t, 1 if off else 0 if m.is_meta else 2, i, m))
    n = len(events)
    for t, text in texts:
        ev.append((t, 0, n, mido.MetaMessage("lyrics", text=text)))
    for a, b, note in notes:
        velocity = before.get((a, note), (b, 100))[1]
        ev += [(a, 2, n, mido.Message("note_on", note=note, velocity=velocity)), (b, 1, n, mido.Message("note_off", note=note, velocity=0))]
    ev.sort(key=lambda e: e[:3])
    out, now = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0)]), 0
    for t, _, _, m in ev:
        out.append(m.copy(time=t - now))
        now = t
    out.append(mido.MetaMessage("end_of_track", time=max(0, end - now)))
    return out


def write_drums(mid, data):
    hits, overdrive, fills = check_drums(data)
    if not hits[3]:
        raise ValueError("there are no Expert notes left; the chart wasn't saved")
    old = _track(mid, "drums")
    disco = _disco(old) if old is not None else []
    length = max(1, mid.ticks_per_beat // 8)
    notes = {}
    for d, rows in hits.items():
        for t, k in rows:
            if k == drums.KICK2:
                if d == 3:
                    notes[(t, drums.DOUBLE_KICK)] = t + length
                continue
            if _flipped(disco, d, t):
                k = {drums.SNARE: drums.YC, drums.YC: drums.SNARE}.get(k, k)
            notes[(t, chartfile.GEM_BASE[d] + drums.COLOR[k])] = t + length
            if k in drums.TOM_MARKER:
                notes[(t, drums.TOM_MARKER[k])] = t + length
    starts = {}
    for t, n in sorted(notes):
        starts.setdefault(n, []).append(t)
    out = []
    for n, ticks in starts.items():  # a note may not run into the next one in its lane
        for t, nxt in zip(ticks, ticks[1:] + [None]):
            out.append((t, min(t + length, nxt) if nxt else t + length, n))
    for n, spans in ((OVERDRIVE, overdrive), *((f, fills) for f in drums.FILL)):
        out += [(a, b, n) for a, b in spans]
    drop = {drums.DOUBLE_KICK, OVERDRIVE, *drums.FILL, *drums.TOM_MARKER.values()}
    for base in chartfile.GEM_BASE.values():
        drop.update(range(base, base + 5))
    drums.put_track(mid, _rebuild(old, PARTS["drums"], drop, out))
    return {"notes": len(hits[3]), "counts": {d: len(n) for d, n in hits.items()}}


def write_vocals(mid, data):
    old = _track(mid, "vocals")
    held = _held(old) if old is not None else []
    sung = {a for a, _, n, _ in held if n in VOCAL_NOTES}
    notes, phrases, overdrive = check_vocals(data)
    if not notes:
        raise ValueError("there are no vocal notes left; the chart wasn't saved")
    out = [(a, b, p) for a, b, p, _ in notes] + [(a, b, PHRASES[0]) for a, b in phrases] + [(a, b, OVERDRIVE) for a, b in overdrive]
    drop = {*VOCAL_NOTES, *PHRASES, OVERDRIVE}
    drums.put_track(mid, _rebuild(old, PARTS["vocals"], drop, out, [(a, t) for a, _, _, t in notes],
                                  lambda t, m: t in sung and m.type in ("lyrics", "text") and not m.text.lstrip().startswith("[")))
    return {"notes": len(notes), "phrases": len(phrases),
            "pitch_range": [min(n[2] for n in notes), max(n[2] for n in notes)]}


def save(staging, name, part, data, version, credit=None):
    """Write an edited part. version: the chart's version when it was opened, so that a chart changed
    since (in another program or tab) isn't overwritten. Returns {"version", ...}."""
    if part not in PARTS:
        raise ValueError("unknown part")
    target = Target(staging, name, fresh=True)
    if target.version() != version:
        raise ValueError("this chart has changed since it was opened; open it again to edit the new one")
    mid = target.midi()
    result = (write_drums if part == "drums" else write_vocals)(mid, data)
    path = target.dir / "notes.mid"
    if not target.staged:
        _keep(target.dir, "notes.mid")
    tmp = path.with_name("notes.mid.tmp")
    mid.save(str(tmp))
    os.replace(tmp, path)
    if not target.staged:
        _credit(target.dir, credit)
        if target.finish:
            target.finish()
        _sync_state(target)
    else:
        _sync_manifests(target, part, result)
    return {**result, "version": target.version(), "has_backup": (target.dir / ("notes.mid" + SUFFIX)).exists()}


def _keep(song_dir, name):
    if (song_dir / name).exists() and not (song_dir / (name + SUFFIX)).exists():
        shutil.copy2(song_dir / name, song_dir / (name + SUFFIX))


def _credit(song_dir, credit):
    ini = song_dir / "song.ini"
    if not (credit or "").strip() or not ini.exists():
        return
    lines, fmt = chartfile.read_ini_lines(ini)
    new, changed = chartfile.credit_lines(lines, credit, ("charter", "frets"))
    if changed:
        _keep(song_dir, "song.ini")
        chartfile.write_ini_lines(ini, new, fmt)


def _sync_state(target):
    """Don't have the background check read the chart again: the edit didn't add or remove a part."""
    with library.edit_state(target.staging) as state:
        e = state["songs"].get(target.source or "")
        if e and e.get("vocals_checked"):
            e["vocals_checked"] = library._chart_key(target.dir / "notes.mid")


def _sync_manifests(target, part, result):
    """The review page's timeline and counts come from the manifests: the split's and its variants'."""
    import vocals
    spans = {stemsplit.STEM_MAP[s][0]: v for s, v in stemsplit.chart_spans(target.dir).items()}
    for folder, m in library.staged_folders(target.staging, target.manifest["source"], kinds=("split", "vocals")).items():
        if m.get("chart_dir") != target.manifest["chart_dir"]:
            continue
        m["chart"] = spans
        if m.get(f"{part}_chart"):
            m[f"{part}_chart"].update(result, edited=True)
        if part == "drums":  # checked by hand now
            m["flags"] = [f for f in m.get("flags", []) if f != vocals.DRUMS_FLAG]
        (target.staging / folder / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        if not m.get("variant_of"):
            with library.edit_state(target.staging) as state:
                e = state["songs"].get(m["source"])
                if e and e.get("status") == "split":
                    e["flags"] = m.get("flags", [])


def restore(staging, name):
    """Put back a song's chart (and song.ini) from before its first edit here."""
    target = Target(staging, name, fresh=True)
    if target.staged or not (target.dir / ("notes.mid" + SUFFIX)).exists():
        raise ValueError("there's no earlier chart to go back to")
    record = library._read_record(target.dir) or library._read_record(target.dir, library.VOCALS_RECORD) or {}
    if (record.get("vocals") or {}).get("edited_before"):
        raise ValueError("vocals or drums were charted for this song after the edits; take those out first")
    for n in ("notes.mid", "song.ini"):
        if (target.dir / (n + SUFFIX)).exists():
            os.replace(target.dir / (n + SUFFIX), target.dir / n)
    if target.finish:
        target.finish()
    _sync_state(target)


# ---------------------------------------------------------------- help from the audio

def rebuild_lower(staging, name, expert):
    """Hard, Medium and Easy made from edited Expert drums."""
    grid = drums.Grid(Target(staging, name).midi())
    hits = check_drums({"difficulties": {3: expert}})[0][3]
    return {d: [list(h) for h in n] for d, n in drums.reduce(hits, grid).items()}


def analysis(staging, name, part, cache_dir, log=print):
    """What to draw behind the notes, every 10 ms (cached): vocals' pitch and loudness, or for drums
    how loud the stem is and how suddenly it gets louder."""
    target = Target(staging, name)
    tracks = target.tracks()
    files = [tracks[n] for n in (["vocals", "vocals_1", "vocals_2"] if part == "vocals" else
                                 [n for n in tracks if n.startswith("drums")]) if n in tracks]
    if not files:
        raise ValueError(f"there's no separate {part} track to listen to")
    stat = [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files]
    ours = part == "vocals" and len(files) == 1 and _charted_here(target)  # drawn from what the notes were made from
    path = Path(cache_dir) / f"edit-{part}-{hashlib.sha1(json.dumps([4 if ours else 3, *stat]).encode()).hexdigest()[:20]}.json"
    if path.exists():
        return path
    import librosa
    import vocals
    log("reading the audio")
    x, sr = None, None
    for f in files:
        a, sr = stemsplit.read_audio(f)
        audio = a
        a = a.mean(axis=1)
        n = max(len(a), 0 if x is None else len(x))
        x = np.pad(a, (0, n - len(a))) + (0 if x is None else np.pad(x, (0, n - len(x))))
    if part == "vocals":
        x16 = vocals.to_16k_mono(x[:, None], sr)
        if ours:
            midi, _, _ = vocals.lead_pitch(audio, sr, vocals.device(), cache_dir, log)
        else:
            log("tracking the pitch")
            midi, _, _ = vocals.track_pitch(x16, vocals.device())
        midi = midi - vocals.song_tuning(midi)  # so in-tune singing sits on the note lines
        rms = librosa.feature.rms(y=x16, frame_length=1024, hop_length=160, center=True)[0]
        out = {"pitch": [None if np.isnan(p) else round(float(p), 1) for p in midi]}
    else:
        hop = sr // 100
        rms = librosa.feature.rms(y=x, frame_length=512, hop_length=hop, center=True)[0]
        mel = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=1024, hop_length=hop, n_mels=48, fmax=16000)
        db = librosa.power_to_db(mel, ref=np.max)
        rise = np.maximum(0, np.diff(db, axis=1, prepend=db[:, :1]))
        bands = [rise[a:b].mean(axis=0) for a, b in ((0, 6), (6, 26), (26, 48))]  # kick, snare and toms, cymbals
        out = {"rise": [np.round(np.clip(b / (np.percentile(b, 99.5) + 1e-6), 0, 1), 2).tolist() for b in bands]}
    level = 20 * np.log10(rms + 1e-6)
    out.update(hop=0.01, level=np.round(np.clip((level - level.max() + 50) / 50, 0, 1), 2).tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _words(line):
    """The words of a phrase's lyrics as charted ("hang-", "in'", "+", ...), each [(syllable, as written)]:
    without slides, marks such as "#" for speech, and words with nothing to listen for."""
    import vocals
    out, parts = [], []
    for x in (str(x).strip() for x in line):
        s = re.sub(r"[#^*%$/_\xa7]", "", x)
        if not s or s.startswith("+"):
            continue
        parts.append((s, x))
        if not s.endswith(("-", "=")):
            out.append(parts)
            parts = []
    if parts:
        out.append(parts)
    return [w for w in out if vocals.letters("".join(s for s, _ in w))]


def _check_path(target, cache_dir):
    """Where a song's areas to check are kept: by its vocal track, so they outlast edits to the chart."""
    path = target.tracks().get("vocals")
    if path is None:
        return None
    # Not by path or date: a .sng is unpacked again after each save.
    key = [target.name, path.name, path.stat().st_size]
    return Path(cache_dir) / f"check-vocals-{hashlib.sha1(json.dumps(key).encode()).hexdigest()[:20]}.json"


def _write_check(path, areas):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(areas), encoding="utf-8")
    os.replace(tmp, path)


def saved_check(staging, name, cache_dir):
    """What find_check() found last time, with what's been ticked off since; None if it hasn't run."""
    path = _check_path(Target(staging, name), cache_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None


def tick_check(staging, name, cache_dir, index, done):
    """Mark an area to check as checked, or not."""
    path = _check_path(Target(staging, name), cache_dir)
    areas = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else []
    if not 0 <= index < len(areas):
        raise ValueError("that list has changed; open the song again")
    areas[index]["done"] = bool(done)
    _write_check(path, areas)


def find_check(staging, name, cache_dir, log=print):
    """Listen to the vocal track for areas of the charted vocals worth checking:
    [{"a", "b" (seconds of audio), "kind", "text", "done"}], kind "unsure" (a phrase whose words were hard
    to hear there) or "uncharted" (singing with no notes)."""
    import vocals
    ok, why = vocals.available()
    if not ok:
        raise ValueError(why)
    target = Target(staging, name)
    path = target.tracks().get("vocals")
    if path is None:
        raise ValueError("there's no separate vocal track to listen to")
    song = load(staging, name)
    part = song["parts"].get("vocals")
    if not part:
        raise ValueError("this song has no vocals charted")
    sec = lambda t: chartdoctor.seconds(t, song["tempos"], song["tpb"]) + song["delay"]  # noqa: E731
    spans, lines = [], []
    for a, b in part["phrases"]:
        notes = [n for n in part["notes"] if a <= n[0] < b]
        words = ["".join(s.rstrip("-=") for s, _ in w) for w in _words([n[3] for n in notes])]
        if words:
            lines.append(words)
            spans.append((sec(notes[0][0]), sec(notes[-1][1])))
    x = vocals.to_16k_mono(*stemsplit.read_audio(path))
    dev = vocals.device()
    log("listening for the words")
    aligned = vocals.align(x, lines, dev) if lines else []
    log("listening for singing with no notes")
    _, voiced, _ = vocals.track_pitch(x, dev)
    areas = [{"a": round(a, 2), "b": round(b, 2), "kind": "unsure", "text": " ".join(words)}
             for (a, b), words, heard in zip(spans, lines, aligned) if vocals.unsure_line(heard, voiced)]
    areas += [{"a": a, "b": b, "kind": "uncharted", "text": ""}
              for a, b in vocals.sung_without_lyrics(voiced, [(sec(n[0]), sec(n[1])) for n in part["notes"]])]
    areas = [{**x, "done": False} for x in sorted(areas, key=lambda x: x["a"])]
    _write_check(_check_path(target, cache_dir), areas)
    return areas


def retime(staging, name, lines, start, end, cache_dir, log=print):
    """Phrases of sung syllables timed (and pitched) again from the vocal track between start and end
    seconds. lines: per phrase, its lyrics as charted ("hang-", "in'", "+", ...).
    Returns {"notes": [[start tick, end tick, pitch, lyric, phrase index]]}."""
    import vocals
    ok, why = vocals.available()
    if not ok:
        raise ValueError(why)
    target = Target(staging, name)
    path = target.tracks().get("vocals")
    if path is None:
        raise ValueError("there's no separate vocal track to listen to")
    found = [_words(line) for line in lines]
    words = [[[s for s, _ in w] for w in line] for line in found]
    charted = [x for line in found for w in line for _, x in w]  # each syllable to time, exactly as written
    if not any(words):
        raise ValueError("these phrases have no words to listen for")
    audio, sr = stemsplit.read_audio(path)
    start, end = max(0.0, start), min(end, len(audio) / sr)
    if end - start < 0.5:
        raise ValueError("there's no room for these phrases there")
    pitch = vocals.lead_pitch(audio, sr, vocals.device(), cache_dir, log)
    log("listening")
    x = vocals.to_16k_mono(audio, sr)
    events, spoken, k = [], False, 0
    for e in vocals.chart_window(x, words, start, end, pitch):
        if e[3] != "+":
            e[3], k = charted[k], k + 1
            spoken = "#" in e[3] or "^" in e[3]
        elif spoken:  # spoken syllables have no pitch to slide to
            events[-1][1] = e[1]
            continue
        events.append(e)
    mid = target.midi()
    delay = float(load(staging, name)["delay"])
    notes = vocals.quantise([[a - delay, b - delay, *rest] for a, b, *rest in events], vocals.seconds_to_ticks(mid),
                            mid.ticks_per_beat // vocals.GRID_DIVISION)
    return {"notes": [list(n) for n in notes]}


def songs(staging):
    """Songs the editor can open: [{"target", "name", "staged", "note"}]."""
    out = []
    for folder, m in library.staged_folders(staging, kinds=("split", "vocals")).items():
        parts = library._chart_parts(m)
        if parts and not m.get("variant_of"):
            out.append({"target": folder, "name": m["song"], "staged": True, "note": f"{' and '.join(parts)} charted here"})
    for source, e in library.load_state(staging)["songs"].items():
        if e.get("status") in ("committed", "stems"):
            parts = [p for p in ("vocals", "drums") if e.get(f"{p}_added")]
            out.append({"target": source, "name": e.get("name") or Path(source).stem, "staged": False,
                        "note": f"{' and '.join(parts)} charted here" if parts else ""})
    return sorted(out, key=lambda s: (not s["staged"], s["name"].lower()))
