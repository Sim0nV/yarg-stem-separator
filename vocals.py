"""Chart lead vocals (PART VOCALS) from pasted lyrics and the separated vocal stem.

  lyrics -> forced alignment (torchaudio's HuBERT Large English model) -> a time for every word and letter
  vocal stem -> pitch track (CREPE) -> one note per syllable, slides where the pitch moves
  notes -> snapped to the chart's own tempo map and written into a copy of notes.mid
  (a notes.chart is converted to notes.mid first: a .chart has no way to store pitched vocals)

Used by the review page for staged songs that have no vocals charted: add_vocals() charts
them and re-assembles the staged split from its saved raw model outputs, so vocals.ogg is
split out too. For songs committed earlier with a vocals.ogg, stage_committed() charts them
from that file. Nothing in the song folder changes until the chart is committed.
"""

import json
import re
import shutil
import unicodedata
from pathlib import Path

import numpy as np

import stemsplit

SR = 16000  # both models work at 16 kHz
HOP = 0.01  # pitch frames
GRID_DIVISION = 8  # snap notes to 1/32 (ticks per beat / 8)
VOCAL_RANGE = (36, 84)  # pitches YARG / Rock Band accept for vocal notes
PHRASE_NOTE, OVERDRIVE_NOTE = 105, 116
ALIGN_BUNDLE = "HUBERT_ASR_LARGE"  # beat MMS_FA (same size) on hand-charted songs, most on held "ooh"s
ALIGN_MODEL_FILE = "hubert-asr-large.pth"
GENERATED = {"vocals": "vocals_chart", "drums": "drums_chart"}  # generated part -> its report in the manifest
DRUMS_FLAG = "drums: charted automatically; listen and check them in the chart editor before committing"
CHART_DIR = "chart"  # inside a staged folder: the generated notes.mid / song.ini
CACHE_DIR = "doctor-cache"  # inside the staging folder
MAX_DELAY_MS = 100  # song.ini delay / .chart Offset small enough for vocal notes to ignore


def available():
    """(True, "") if vocal charting can run here, else (False, reason)."""
    import importlib
    try:
        for name in ("pyphen", "torchcrepe", "torchaudio.pipelines", "torchaudio.functional"):
            importlib.import_module(name)
        import torchaudio
        getattr(torchaudio.pipelines, ALIGN_BUNDLE)
        getattr(torchaudio.functional, "forced_align")
    except (ImportError, AttributeError) as e:
        return False, f"vocal charting needs packages this setup doesn't have ({e}); run the launcher again to update"
    return True, ""


# ---------------------------------------------------------------- lyrics

QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'", "“": '"', "”": '"',
                        "–": "-", "—": " ", "…": " "})
# Characters with a special meaning in YARG / Rock Band lyric events.
LYRIC_SPECIAL = re.compile(r"[#^+%$/=\"*§_<>\[\]{}]")


def latin1(text):
    """MIDI lyric events are Latin-1: drop accents only where a character doesn't fit."""
    return "".join(c if ord(c) < 256 else unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode()
                   for c in text)


def letters(text):
    """What the aligner can hear: lower-case a-z and apostrophes."""
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z']", "", text)


def parse_lyrics(text):
    """Lead-vocal lines from pasted lyrics.

    Skips blank lines and section labels like [Chorus]; text in (parentheses) is backing
    vocals and is left out. Returns (lines, notes): lines are lists of display words."""
    lines, backing, unplayable = [], 0, []
    for raw in text.translate(QUOTES).splitlines():
        raw = raw.strip()
        if not raw or re.fullmatch(r"\[.*\]|\{.*\}|(?i:(pre-?)?(verse|chorus|bridge|intro|outro|refrain|hook|solo)\b.*):", raw):
            continue
        lead = re.sub(r"\([^)]*\)?", " ", raw)
        if lead.strip() != raw:
            backing += 1
        words = []
        for w in LYRIC_SPECIAL.sub("", lead).split():
            w = w.strip(",.;:!?").strip("-")
            if not w:
                continue
            if not letters(w):
                unplayable.append(w)
                continue
            words.append(latin1(w))
        if words:
            lines.append(words)
    notes = []
    if backing:
        notes.append(f"{backing} line{'s' if backing > 1 else ''} with backing vocals in (parentheses): those parts were left out")
    if unplayable:
        notes.append(f"couldn't chart {', '.join(sorted(set(unplayable)))} (write numbers and symbols out as words)")
    return lines, notes


def lyric_data():
    """Learned from hand-made vocal charts (weights/lyrics.json): "syllables", how charters split words the
    hyphenation dictionary gets wrong for singing; "late", how many seconds after a syllable starts the
    aligner hears its first letter (vowels: about 0.1 s), [at the start of a word, inside one]."""
    global _lyric_data
    if _lyric_data is None:
        path = Path(__file__).resolve().parent / "weights" / "lyrics.json"
        _lyric_data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"syllables": {}, "late": {}}
    return _lyric_data


_lyric_data = None


def syllables(word, dic):
    """Display syllables of a word: 'hangin'' -> ['hang-', "in'"]; 'twenty-one' -> ['twen-', 'ty=', 'one'].

    A trailing '-' joins a syllable to the next one; '=' shows as a real hyphen in game."""
    out = []
    parts = [p for p in word.split("-") if p]
    for pi, part in enumerate(parts):
        known = lyric_data()["syllables"].get(letters(part))
        if known and len(letters(part)) == len(part):
            cuts = np.cumsum([0] + [len(s) for s in known.split("-")])
            sy = [part[a:b] for a, b in zip(cuts, cuts[1:])]
        else:
            sy = dic.inserted(part).split("-") if len(letters(part)) > 3 else [part]
        sy = [s for s in sy if s]
        for si, s in enumerate(sy):
            last_of_part, last_of_word = si == len(sy) - 1, pi == len(parts) - 1 and si == len(sy) - 1
            out.append(s if last_of_word else s + ("=" if last_of_part else "-"))
    return out


# ---------------------------------------------------------------- analysis

def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_16k_mono(audio, sr):
    import librosa
    x = librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=SR)
    return (x / (np.abs(x).max() + 1e-9) * 0.9).astype(np.float32)


def align(x, lines, dev):
    """Force-align lyric lines to 16 kHz vocal audio. Returns per line: [{word, start, end, chars, score}]."""
    return align_emissions(*emissions(x, dev), lines)


def emissions(x, dev):
    """(log-probabilities per frame and label, frames per second, {label: index}) for 16 kHz audio."""
    import torch
    import torchaudio

    bundle = getattr(torchaudio.pipelines, ALIGN_BUNDLE)
    model = bundle.get_model(dl_kwargs={"model_dir": str(stemsplit.MODELS_DIR),
                                        "file_name": ALIGN_MODEL_FILE}).to(dev).eval()
    # Upper-case letters, "'" and "|" (between words), plus a "*" wildcard column added below.
    dic = {c: i for i, c in enumerate(bundle.get_labels() + ("*",))}
    chunk, ctx = 20 * SR, 2 * SR  # 20 s windows with 2 s of context either side
    ems = []
    with torch.inference_mode():
        for s in range(0, len(x), chunk):
            a, b = max(0, s - ctx), min(len(x), s + chunk + ctx)
            e, _ = model(torch.from_numpy(x[a:b])[None].to(dev))
            fps = e.shape[1] / ((b - a) / SR)
            i0 = int(round((s - a) / SR * fps))
            ems.append(e[0, i0:i0 + int(round(min(chunk, len(x) - s) / SR * fps))].float().cpu())
    del model
    em = torch.log_softmax(torch.cat(ems), dim=-1)
    em = torch.cat([em, torch.zeros(len(em), 1)], dim=1)  # "*" matches anything at no cost
    fps = em.shape[0] / (len(x) / SR)
    return em, fps, dic


def align_emissions(em, fps, dic, lines):
    """align() from emissions(): the most likely place for every letter of the lyrics."""
    import torch
    import torchaudio.functional as F

    tokens, owner = [], []  # a "*" token between lines soaks up ad-libs and backing vocals
    for li, words in enumerate(lines):
        tokens.append(dic["*"]); owner.append(None)
        for wi, w in enumerate(words):
            if wi:
                tokens.append(dic["|"]); owner.append(None)
            for c in letters(w):
                tokens.append(dic[c.upper()]); owner.append((li, wi))
    tokens.append(dic["*"]); owner.append(None)
    if len(tokens) * 2 > em.shape[0]:
        raise ValueError("the lyrics are far longer than the song: are they for this song?")
    ali, scores = F.forced_align(em[None], torch.tensor([tokens], dtype=torch.int32), blank=0)
    spans = F.merge_tokens(ali[0], scores[0].exp())
    chars = {}
    for sp, o in zip(spans, owner):
        if o is not None:
            chars.setdefault(o, []).append((sp.start / fps, sp.end / fps, float(sp.score)))
    out = []
    for li, words in enumerate(lines):
        wl = []
        for wi, w in enumerate(words):
            cs = chars[(li, wi)]
            wl.append({"word": w, "start": cs[0][0], "end": cs[-1][1], "chars": [c[:2] for c in cs],
                       "score": float(np.mean([c[2] for c in cs]))})
        out.append(wl)
    return out


def track_pitch(x, dev):
    """Per 10 ms frame: (MIDI pitch, NaN where unvoiced; voiced mask; loudness in dB)."""
    import librosa
    import torch
    import torchcrepe
    f0, per = torchcrepe.predict(torch.from_numpy(x)[None], SR, hop_length=int(SR * HOP), fmin=60, fmax=1000,
                                 model="full", batch_size=256, device=dev, return_periodicity=True,
                                 decoder=torchcrepe.decode.viterbi)
    if dev == "cuda":
        torch.cuda.empty_cache()
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=int(SR * HOP), center=True)[0]
    n = min(f0.shape[1], len(rms))
    f0, per, db = f0[0, :n].cpu().numpy(), per[0, :n].cpu().numpy(), 20 * np.log10(rms[:n] + 1e-9)
    voiced = (per > 0.4) & (db > np.percentile(db, 95) - 30)
    return np.where(voiced, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan), voiced, db


LEAD_GAP = 30  # frames around the lead in which another voice's pitch is left out


def loudness(audio, sr):
    """Power per 10 ms frame, averaged over 300 ms."""
    from scipy.ndimage import uniform_filter1d
    x, hop = audio.mean(axis=1), int(sr * HOP)
    n = len(x) // hop
    return uniform_filter1d((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1), 30)


def prefer_lead(whole, lead, louder):
    """track_pitch() of a whole vocal track, following the lead singer where they're the louder voice.

    whole, lead: track_pitch() of the vocal track and of its lead; louder: frames where the lead is at least
    as loud as the backing vocals. Elsewhere (a choir, or a lead the model took for backing) the whole track is
    the better guide: on hand-charted songs, always following the split-off lead was worse than never doing so."""
    from scipy.ndimage import distance_transform_edt
    n = min(len(whole[0]), len(lead[0]), len(louder))
    (midi, voiced, db), sung = (a[:n] for a in whole), lead[0][:n]
    use = lead[1][:n] & louder[:n]
    out = np.where(use, sung, midi)
    if use.any():  # between the lead's notes (consonants), don't jump to the other voice
        dist, i = distance_transform_edt(~use, return_indices=True)
        out[~use & (dist <= LEAD_GAP) & ~(np.abs(midi - sung[i[0]]) <= 2)] = np.nan
    return out, voiced | use, db


def lead_pitch(audio, sr, dev, cache_dir=None, log=print):
    """track_pitch() of a vocal track, following the lead singer through harmonies and doubled parts.

    A pitch tracker hears one voice at a time, and in a stacked chorus often picks a lower part than the lead.
    Splitting off the lead takes about a minute, so the result is kept in cache_dir."""
    import hashlib
    x = to_16k_mono(audio, sr)
    path = Path(cache_dir) / f"lead-pitch-1-{hashlib.sha1(x.tobytes()).hexdigest()[:20]}.npz" if cache_dir else None
    if path and path.exists():
        with np.load(path) as z:
            return z["midi"], z["voiced"], z["db"]
    log("tracking pitch")
    whole = track_pitch(x, dev)
    try:
        log("finding the lead singer")
        try:
            lead = stemsplit.lead_vocals(audio, sr)
        finally:
            stemsplit.unload_backing_model()
        louder = loudness(lead, sr) >= loudness(audio - lead, sr)
        log("tracking the lead's pitch")
        midi, voiced, db = prefer_lead(whole, track_pitch(to_16k_mono(lead, sr), dev), louder)
    except Exception as e:  # e.g. the model couldn't be downloaded
        log(f"couldn't split off the lead singer, using the whole vocal track ({e})")
        return whole
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, midi=midi, voiced=voiced, db=db)
        tmp.replace(path)
    return midi, voiced, db


def voiced_end(voiced, a, limit, max_gap=6):
    """Last frame of the voiced run starting at frame a (gaps under 60 ms bridged), capped at limit."""
    gap = 0
    for i in range(a, limit):
        gap = 0 if voiced[i] else gap + 1
        if gap > max_gap:
            return i - gap + 1
    return limit


def song_tuning(midi):
    """How far the singing is from concert pitch, in semitones (-0.5 to 0.5); 0 when it's unclear."""
    sung = midi[~np.isnan(midi)]
    if len(sung) < 200:
        return 0.0
    z = np.exp(2j * np.pi * sung).mean()
    return float(np.angle(z) / 2 / np.pi) if abs(z) > 0.12 else 0.0


def song_scale(midi):
    """The 7 pitch classes of the key most of the singing is in, or None when no key stands out."""
    sung = midi[~np.isnan(midi)]
    if len(sung) < 200:
        return None
    share = np.bincount(np.round(sung).astype(int) % 12, minlength=12) / len(sung)
    scales = [{(k + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)} for k in range(12)]
    best = max(scales, key=lambda s: sum(share[i] for i in s))
    return best if sum(share[i] for i in best) >= 0.8 else None


# How notes are cut from the pitch curve; tuned on Harmonix's vocal charts.
OUT_OF_KEY = 0.35  # a note outside the key must fit this much better (semitones)
END_DROP = 8  # dB under a note's loudest part where it ends
SLIDE_FROM = 0.25  # shortest syllable (s) that can slide
SLIDE_STEP, SLIDE_HOLD = 1.2, 8  # pitch change (semitones) that starts a slide note, and frames it must last


def fix_octaves(events):
    """Move notes that are an octave away from the notes around them (a tracking error) back in line.

    Compared with the neighbours, not the whole song: a chorus may well be an octave above the verses."""
    pitches = [e[2] for e in events]
    for i, e in enumerate(events):
        near = pitches[max(0, i - 4):i] + pitches[i + 1:i + 5]
        if near:
            med = np.median(near)
            for shift in (-12, 12):
                if abs(e[2] - med) > 8 and abs(e[2] + shift - med) <= 2:
                    e[2] += shift
                    break


def syllable_notes(aligned, midi, voiced, db):
    """[[start s, end s, pitch, lyric, line index], ...] with '+' slide notes where the pitch moves.

    A word can bring its own "syllables" (as charted: "hang-", "in'"); otherwise it's split here."""
    import pyphen
    from scipy.ndimage import median_filter

    dic, late = pyphen.Pyphen(lang="en_US"), lyric_data()["late"]
    notes = []
    for li, words in enumerate(aligned):
        for w in words:
            pos, chars = 0, w["chars"]
            for si, s in enumerate(w.get("syllables") or syllables(w["word"], dic)):
                n = max(1, len(letters(s)))
                c0, c1 = chars[min(pos, len(chars) - 1)], chars[min(pos + n, len(chars)) - 1]
                start = max(0.0, c0[0] - late.get(letters(s)[:1], (0, 0))[si > 0])
                if notes:
                    start = max(start, notes[-1]["start"] + 0.06)
                notes.append({"line": li, "text": s, "start": start, "end": max(c1[1], start + 0.06)})
                pos += n
    midi = midi - song_tuning(midi)
    scale = song_scale(midi)

    def nearest(p):
        low = int(np.floor(p))
        return min((low, low + 1), key=lambda n: abs(p - n) + (OUT_OF_KEY if scale and n % 12 not in scale else 0))

    for i, n in enumerate(notes):  # hold each syllable for as long as the singing carries on
        nxt = notes[i + 1]["start"] if i + 1 < len(notes) else n["end"] + 2
        a, limit = int(n["start"] / HOP), min(len(voiced), int(nxt / HOP) - 2)
        end = a + 5
        if limit > a:
            heard = min(int(n["end"] / HOP), max(limit, a + 3))  # never end before its last letter
            end = max(heard, voiced_end(voiced, min(a + 8, limit), limit))
            if end - a > 8:  # ... or until it has faded out
                quiet = np.percentile(db[a:end], 90) - END_DROP
                while end > max(heard, a + 6) and db[min(end, len(db)) - 1] < quiet:
                    end -= 1
        n["end"] = max(n["start"] + 0.05, min(end * HOP, nxt - 0.03, n["start"] + 5.0))

    events, last_pitch = [], 60
    for n in notes:
        a, b = n["start"], n["end"]
        seg = midi[int(a / HOP):int(b / HOP)]
        ok = ~np.isnan(seg)
        if ok.sum() < 3:  # nothing pitched under this syllable: carry the previous pitch
            events.append([a, b, last_pitch, n["text"], n["line"]])
            continue
        sm = median_filter(np.where(ok, seg, np.nanmedian(seg)), size=7)
        parts = [[0, len(sm)]]
        if b - a >= SLIDE_FROM:
            r = np.round(sm).astype(int)
            parts, s0 = [], 0  # runs of steady pitch; very short ones join the one before
            for i in range(1, len(r) + 1):
                if i == len(r) or (r[i] != r[s0] and abs(sm[i] - np.median(sm[s0:i])) > SLIDE_STEP):
                    if i - s0 >= SLIDE_HOLD or not parts:
                        parts.append([s0, i])
                    else:
                        parts[-1][1] = i
                    s0 = i
        merged = []
        for x0, x1 in parts:
            q = sm[x0:x1]
            if len(q) >= 8:  # the middle of a note: singers scoop into it and fall off its end
                q = q[int(len(q) * 0.25):max(int(len(q) * 0.25) + 4, int(len(q) * 0.85))]
            pitch = nearest(float(np.median(q)))
            if merged and merged[-1][2] == pitch:
                merged[-1][1] = x1
            else:
                merged.append([x0, x1, pitch])
        merged = merged[:4]
        for k, (x0, _, pitch) in enumerate(merged):
            s = a if k == 0 else a + x0 * HOP
            e = b if k == len(merged) - 1 else a + merged[k + 1][0] * HOP
            events.append([s, e, pitch, n["text"] if k == 0 else "+", n["line"]])
        last_pitch = merged[-1][2]

    fix_octaves(events)
    for e in events:
        e[2] = int(min(VOCAL_RANGE[1], max(VOCAL_RANGE[0], e[2])))
    return events


def chart_window(x, lines, start, end, pitch):
    """Time and pitch given syllables again from the 16 kHz vocals between start and end seconds.

    lines: per phrase, its words, each a list of syllables as charted. pitch: lead_pitch() of the whole
    song, for its key and tuning. Returns syllable_notes()'s events
    in seconds from the start of the song, with the phrase's index in lines."""
    dev = device()
    a, b = int(start * SR), int(end * SR)
    em, fps, dic = emissions(x[a:b], dev)
    words = [["".join(s.rstrip("-=") for s in w) for w in line] for line in lines]
    aligned = align_emissions(em, fps, dic, words)
    for line, charted in zip(aligned, lines):
        for w, sy in zip(line, charted):
            w["syllables"] = sy
    midi, voiced, db = pitch
    shift = round(start / HOP) * HOP
    for line in aligned:
        for w in line:
            w["chars"] = [(s + shift, e + shift) for s, e in w["chars"]]
    last = int(end / HOP)
    events = syllable_notes(aligned, midi, np.concatenate([voiced[:last], np.zeros(max(0, len(voiced) - last), bool)]), db)
    return [[s, min(e, end), *rest] for s, e, *rest in events if s < end]


# ---------------------------------------------------------------- chart writing

def seconds_to_ticks(mid):
    """Function mapping seconds to (fractional) ticks on the chart's tempo map."""
    tpb, tempos, tick = mid.ticks_per_beat, [], 0
    for m in mid.tracks[0]:
        tick += m.time
        if m.type == "set_tempo":
            tempos.append((tick, m.tempo))
    if not tempos or tempos[0][0] > 0:
        tempos.insert(0, (0, 500000))
    segs, sec = [], 0.0
    for i, (t, tempo) in enumerate(tempos):
        if i:
            sec += (t - tempos[i - 1][0]) * tempos[i - 1][1] / 1e6 / tpb
        segs.append((t, sec, tempo / 1e6 / tpb))

    def to_tick(s):
        t0, s0, sec_per_tick = next(g for g in reversed(segs) if g[1] <= s or g is segs[0])
        return t0 + (s - s0) / sec_per_tick
    return to_tick


def quantise(events, to_tick, grid):
    """Snap to the grid; keep notes from overlapping, with a small gap between them."""
    snap = lambda s: int(round(to_tick(s) / grid)) * grid  # noqa: E731
    q = []
    for s, e, pitch, text, line in events:
        a = snap(s)
        if q and a <= q[-1][0]:
            a = q[-1][0] + grid
        b = max(snap(e), a + grid // 2)
        if q and q[-1][1] > a - grid // 2:
            q[-1][1] = max(q[-1][0] + grid // 2, a - grid // 2)
        q.append([a, b, pitch, text, line])
    return q


def vocal_track(notes, overdrive_every=4):
    """PART VOCALS track: notes, lyric events, a phrase per lyric line, overdrive on every 4th phrase."""
    import mido
    ev = []
    lines = sorted({n[4] for n in notes})
    for k, li in enumerate(lines):
        ns = [n for n in notes if n[4] == li]
        a, b = ns[0][0], ns[-1][1]
        for note in (PHRASE_NOTE,) + ((OVERDRIVE_NOTE,) if k % overdrive_every == overdrive_every - 1 else ()):
            ev += [(a, 1, mido.Message("note_on", note=note, velocity=100)),
                   (b, 0, mido.Message("note_off", note=note, velocity=0))]
    for a, b, pitch, text, _ in notes:
        ev += [(a, 2, mido.MetaMessage("lyrics", text=text)),
               (a, 3, mido.Message("note_on", note=pitch, velocity=100)),
               (b, 0, mido.Message("note_off", note=pitch, velocity=0))]
    ev.sort(key=lambda e: (e[0], e[1]))
    track, now = mido.MidiTrack([mido.MetaMessage("track_name", name="PART VOCALS", time=0)]), 0
    for at, _, m in ev:
        track.append(m.copy(time=at - now))
        now = at
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track, len(lines)


def write_song_ini(src, dst, extra=None, credit=None, ratings=None):
    """Copy song.ini with the new part's difficulty set, keeping its formatting and line endings.

    ratings: {key: value}, e.g. {"diff_vocals": 2}; a rating the song already has is kept.
    extra: {key: value} to add, for settings song.ini doesn't have yet (made from scratch if src is missing).
    credit: a charter name to add to the charter credits."""
    import chartfile
    raw = src.read_bytes() if src.exists() else b"[song]\r\n"
    nl = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.decode("utf-8-sig", errors="replace").splitlines()
    add = []
    for key, value in (ratings or {"diff_vocals": 2}).items():
        for i, line in enumerate(lines):
            m = re.match(rf"\s*{key}\s*=\s*(-?\d+)?", line, re.I)
            if m:
                if m.group(1) is None or int(m.group(1)) < 0:
                    lines[i] = f"{key} = {value}"
                break
        else:
            add.append(f"{key} = {value}")
    add += [f"{k} = {v}" for k, v in (extra or {}).items()]
    if add:
        head = next((i for i, line in enumerate(lines) if line.strip().lower() == "[song]"), None)
        if head is None:
            lines[:0] = ["[song]"]
            head = 0
        lines[head + 1:head + 1] = add
    lines = chartfile.credit_lines(lines, credit, ("charter",))[0]
    dst.write_bytes(nl.join(s.encode("utf-8") for s in lines) + nl)


def delay_ms(chart_src):
    """How far the chart is shifted against the audio: song.ini's delay, else a .chart's Offset."""
    import chartfile
    try:
        return float(chartfile.ini_values(Path(chart_src) / "song.ini")["delay"])
    except (KeyError, ValueError):
        pass
    src = stemsplit.chart_file(chart_src)
    return chartfile.parse(src).offset * 1000 if src is not None and src.suffix == ".chart" else 0.0


class ChartSource:
    """A chart to add a generated part to: chart_src's notes.mid, or its notes.chart converted.

    save() writes the chart and song.ini; out_dir may be chart_src itself."""

    def __init__(self, chart_src):
        import chartfile
        chart_src = Path(chart_src)
        src = stemsplit.chart_file(chart_src)
        if src is None:
            raise ValueError("this song has no notes.mid or notes.chart to add the new part to")
        delay = delay_ms(chart_src)
        if abs(delay) >= MAX_DELAY_MS:
            raise ValueError(f"this song's chart is shifted {delay:g} ms against its audio (song.ini's delay or the "
                             ".chart's Offset), which charting can't allow for yet")
        self.name, self.extra, self.ini = src.name, {}, None
        if src.suffix == ".chart":
            self.extra = chartfile.ini_additions(chartfile.parse(src), chartfile.ini_values(chart_src / "song.ini"))
        if (chart_src / "song.ini").exists():
            self.ini = (chart_src / "song.ini").read_bytes()
        self.mid = stemsplit.load_chart(chart_src)

    def save(self, out_dir, ratings, credit=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.mid.save(str(out_dir / "notes.mid"))
        if self.ini is not None or self.extra:
            if self.ini is not None:
                (out_dir / "song.ini").write_bytes(self.ini)
            write_song_ini(out_dir / "song.ini", out_dir / "song.ini", self.extra, credit, ratings)


def unsure_line(words, voiced):
    """True when an aligned line (from align()) should be checked: its words were hard to hear, or little is sung there."""
    frames = np.zeros(len(voiced), bool)
    for w in words:
        frames[int(w["start"] / HOP):int(w["end"] / HOP) + 1] = True
    return bool(np.mean([w["score"] for w in words]) < 0.15 or not frames.any() or voiced[frames].mean() < 0.6)


def sung_without_lyrics(voiced, spans):
    """[[start s, end s]] of singing at least a second long and half a second away from any of spans (seconds)."""
    covered = np.zeros(len(voiced), bool)
    for a, b in spans:
        covered[max(0, int(a / HOP) - 50):max(0, int(b / HOP) + 50)] = True
    runs, run = [], None  # gaps under a second are bridged below
    for i, v in enumerate(np.append(voiced & ~covered, False)):
        if v and run is None:
            run = i
        elif not v and run is not None:
            if i - run >= 20:
                runs.append([run * HOP, i * HOP])
            run = None
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < 1:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [[round(a, 1), round(b, 1)] for a, b in merged if b - a >= 1]


def chart(vocal_audio, sr, lyrics, chart_src, out_dir, log=print, credit=None, cache_dir=None):
    """Write out_dir/notes.mid (chart_src's chart plus PART VOCALS) and song.ini. Returns a report.

    A notes.chart is converted to notes.mid; song.ini gains any settings the conversion needs."""
    lines, notes_text = parse_lyrics(lyrics)
    if not lines:
        raise ValueError("no lyrics to chart: paste the words, one sung line per line")
    source = ChartSource(chart_src)
    mid = source.mid
    dev = device()
    x = to_16k_mono(vocal_audio, sr)
    log("aligning lyrics")
    aligned = align(x, lines, dev)
    midi, voiced, db = lead_pitch(vocal_audio, sr, dev, cache_dir, log)
    events = syllable_notes(aligned, midi, voiced, db)

    grid = mid.ticks_per_beat // GRID_DIVISION
    notes = quantise(events, seconds_to_ticks(mid), grid)
    track, phrases = vocal_track(notes)
    mid.tracks = [t for t in mid.tracks if t.name.strip().upper() != "PART VOCALS"]
    mid.tracks.insert(1, track)
    source.save(out_dir, {"diff_vocals": 2}, credit)

    # Where to look first when checking: lines the aligner was unsure of, and singing with no lyrics.
    unsure = [{"time": round(words[0]["start"], 1), "text": " ".join(w["word"] for w in words)}
              for words in aligned if unsure_line(words, voiced)]
    uncharted = sung_without_lyrics(voiced, [(w["start"], w["end"]) for words in aligned for w in words])
    return {"lyrics": lyrics, "notes": len(notes), "phrases": phrases, "lines": len(lines),
            "source_file": source.name, "ini_added": source.extra,
            "pitch_range": [min(n[2] for n in notes), max(n[2] for n in notes)],
            "unsure": unsure, "uncharted": uncharted, "notes_text": notes_text}


# ---------------------------------------------------------------- staged songs

def _restage(staged, m, charted, chart_dir, extra):
    """Re-assemble a staged base split with a different chart, from its saved raw model outputs."""
    staged = Path(staged)
    original = staged / m.get("original_file", "original.ogg")
    mix, sr = stemsplit.read_audio(original)
    stems = {p.stem: stemsplit.fit_length(stemsplit.read_audio(p)[0], len(mix), mix.shape[1])
             for p in (staged / "raw").glob("*.ogg")}
    files, report = stemsplit.assemble(mix, sr, stems, charted, stemsplit.chart_spans(chart_dir))
    keep = ("model", "seconds", "song", "source", "kind", "song_file", "original_file", "con", "sng", "resplit",
            "chart_source", "chart_origin", "vocals_chart", "drums_chart")
    report.update({k: m[k] for k in keep if k in m}, charted=charted, chart_dir=str(chart_dir))
    report.update(extra)
    for k in [k for k in GENERATED.values() if report.get(k) is None]:
        report.pop(k, None)
    if report.get("drums_chart"):
        report["flags"].append(DRUMS_FLAG)
    for p in staged.glob("*.ogg"):
        if p.name != original.name:
            p.unlink()
    for name, data in files.items():
        stemsplit.write_ogg(staged / f"{name}.ogg", data, sr)
    (staged / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for other in staged.parent.glob("*/manifest.json"):  # variants were built from the old chart
        v = stemsplit.read_manifest(other.parent)
        if v and v.get("source") == m["source"] and v.get("variant_of"):
            shutil.rmtree(other.parent)
    return report


def base_folder(staging, folder):
    """The staged base split for a staged folder (variants point at their base)."""
    m = stemsplit.read_manifest(Path(staging) / folder)
    if not m or m.get("kind") != "split":
        raise ValueError("not a staged split")
    base = m.get("raw_from") or folder
    if not (Path(staging) / base / "raw").exists():
        raise ValueError("the raw model outputs for this song are missing; split it again")
    return Path(staging) / base


def add_vocals(staged, lyrics, log=print, credit=None):
    """Chart vocals for a staged split from lyrics, then re-assemble it with vocals.ogg split out."""
    ok, why = available()
    if not ok:
        raise ValueError(why)
    staged = Path(staged)
    m = stemsplit.read_manifest(staged)
    vocal_path = staged / "raw" / "vocals.ogg"
    if not vocal_path.exists():
        raise ValueError("the model produced no vocal track for this song")
    audio, sr = stemsplit.read_audio(vocal_path)
    report = chart(audio, sr, lyrics, current_chart(staged, m), staged / CHART_DIR, log, credit,
                   staged.parent / CACHE_DIR)
    log("re-assembling the split with vocals")
    return add_part(staged, m, "vocals", report)


def chart_source(m):
    """The folder with the chart a staged split's song came with."""
    return Path(m.get("chart_source") or m.get("chart_dir") or m["source"])


def chart_origin(m):
    """{"source_file", "source_sha1"} of the song's own chart when a part was first added to it, or None."""
    return m.get("chart_origin") or m.get("vocals_chart")


def current_chart(staged, m):
    """The folder of the chart to add a part to: with the parts generated so far, or the song's own."""
    return Path(staged) / CHART_DIR if any(m.get(k) for k in GENERATED.values()) else chart_source(m)


def add_part(staged, m, part, report):
    """Re-assemble a staged base split after a part ("vocals" or "drums") was added to its chart."""
    src, origin = chart_source(m), chart_origin(m)
    if not origin:
        name = stemsplit.chart_file(src).name
        origin = {"source_file": name, "source_sha1": _sha1(src / name)}
    origin = {k: origin[k] for k in ("source_file", "source_sha1")}
    return _restage(staged, m, {**m["charted"], part: True}, Path(staged) / CHART_DIR,
                    {"chart_source": str(src), "chart_origin": origin, GENERATED[part]: {**report, **origin}})


def remove_part(staged, part):
    """Undo add_part: the part goes back to not charted, its audio back into song.ogg."""
    staged = Path(staged)
    m = stemsplit.read_manifest(staged)
    if not m.get(GENERATED[part]):
        raise ValueError(f"this split has no generated {part}")
    src = chart_source(m)
    if not any(m.get(k) for p, k in GENERATED.items() if p != part):  # nothing generated is left: the song's own chart
        m.pop("chart_origin", None)
        report = _restage(staged, m, stemsplit.charted_instruments(src), src, {GENERATED[part]: None})
        shutil.rmtree(staged / CHART_DIR, ignore_errors=True)
        return report
    import chartfile
    import mido
    out = staged / CHART_DIR
    mid = mido.MidiFile(str(out / "notes.mid"), clip=True)
    mid.tracks = [t for t in mid.tracks if t.name.strip().upper() != f"PART {part.upper()}"]
    mid.save(str(out / "notes.mid"))
    if (out / "song.ini").exists():
        own = chartfile.ini_values(src / "song.ini")
        lines, fmt = chartfile.read_ini_lines(out / "song.ini")
        keys = {"vocals": ("diff_vocals",), "drums": ("diff_drums", "pro_drums")}[part]
        chartfile.write_ini_lines(out / "song.ini", chartfile.set_ini_values(lines, {k: own.get(k) for k in keys}), fmt)
    return _restage(staged, m, {**m["charted"], part: False}, out, {GENERATED[part]: None})


def remove_vocals(staged):
    """Undo add_vocals: vocals left in song.ogg, with no vocal part."""
    return remove_part(staged, "vocals")


def stage_committed(song_dir, staged, lyrics, source=None, original=None, log=print, credit=None):
    """Chart vocals for a song committed earlier (or one that came with its own stems), from its vocals track.

    Stages the new chart (manifest kind "vocals") with copies of the song's tracks to listen
    to; library.commit_vocals() writes the chart into the song folder. original: the backup
    of the song's original audio, if there is one. Returns the manifest."""
    ok, why = available()
    if not ok:
        raise ValueError(why)
    song_dir, staged = Path(song_dir), Path(staged)
    # Each review track and the song's audio files it's made of: songs that came with their own
    # stems may split drums into drums_1..4 and have a crowd track, which are mixed for listening.
    groups = {yarg: [yarg] for yarg, _, _ in stemsplit.STEM_MAP.values()}
    groups["drums"] += [f"drums_{i}" for i in range(1, 5)]
    groups["song"] = ["song", "crowd"]
    found = {p.stem.lower(): p for p in song_dir.iterdir()
             if p.is_file() and p.suffix.lower() in stemsplit.AUDIO_EXTS and p.stem.lower() != "original"}
    tracks = {n: [found[f] for f in files if f in found] for n, files in groups.items()}
    tracks = {n: ps for n, ps in tracks.items() if ps}
    vocal_path = found.get("vocals")  # vocals.ogg, or e.g. vocals.opus in a .sng
    if vocal_path is None:
        raise ValueError("this song has no vocals.ogg to chart the vocals from")
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    try:
        audio, sr = stemsplit.read_audio(vocal_path)
        report = chart(audio, sr, lyrics, song_dir, staged / CHART_DIR, log, credit, staged.parent / CACHE_DIR)
        report["source_sha1"] = _sha1(song_dir / report["source_file"])
        log("preparing the review")
        parts = {p: stemsplit.read_audio(p) for ps in tracks.values() for p in ps}
        frames, channels = max(len(x) for x, _ in parts.values()), max(x.shape[1] for x, _ in parts.values())
        for p, (x, rate) in parts.items():
            if rate != sr:
                raise ValueError(f"{p.name} has a different sample rate from {vocal_path.name} ({rate} vs {sr} Hz)")
        data = {n: sum(stemsplit.fit_length(parts[p][0], frames, channels) for p in ps) for n, ps in tracks.items()}
        mix = sum(data.values())
        mix_db = stemsplit.rms_db(mix)
        spans = stemsplit.chart_spans(staged / CHART_DIR)
        stems = {}
        for stem, (yarg, _, _) in stemsplit.STEM_MAP.items():
            if yarg not in data:
                stems[stem] = {"file": yarg, "kept": False, "reason": f"no {yarg}.ogg in the song folder"}
                continue
            stems[stem] = {"file": yarg, "kept": True, "level_db": round(stemsplit.rms_db(data[yarg]) - mix_db, 1)}
            if stem in spans:
                stems[stem]["chart_coverage"] = stemsplit.coverage(stemsplit.activity(data[yarg], mix, sr), spans[stem])
        stems["other"] = {"file": "song", "kept": True, "reason": "the song's own song.ogg"}
        for n, ps in tracks.items():
            if len(ps) > 1:
                (stems["other"] if n == "song" else stems[next(s for s, v in stemsplit.STEM_MAP.items() if v[0] == n)]
                 )["reason"] = f"{' + '.join(p.name for p in ps)}, mixed for listening"
            if len(ps) == 1 and ps[0].name == f"{n}.ogg":
                shutil.copy2(ps[0], staged / f"{n}.ogg")
            else:  # several files, or not .ogg: the review page plays <track>.ogg
                stemsplit.write_ogg(staged / f"{n}.ogg", data[n], sr)
        if original and Path(original).exists():
            original_file = "original" + Path(Path(original).stem).suffix  # song.opus.orig -> original.opus
            shutil.copy2(original, staged / original_file)
        else:
            original_file = "original.ogg"
            stemsplit.write_ogg(staged / original_file, mix, sr)
        manifest = {"kind": "vocals", "song": song_dir.name, "source": str(source or song_dir),
                    "song_dir": str(song_dir), "chart_dir": str(staged / CHART_DIR), "chart_source": str(song_dir),
                    "vocals_chart": report, "charted": stemsplit.charted_instruments(staged / CHART_DIR),
                    "stems": stems, "chart": {stemsplit.STEM_MAP[s][0]: v for s, v in spans.items()},
                    "activity": {n: stemsplit.activity(x, mix, sr) for n, x in data.items()},
                    "flags": [], "original_file": original_file}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return manifest


def _sha1(path):
    import hashlib
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()
