"""Chart drums (PART DRUMS, pro drums, all four difficulties) from the separated drum stem.

  drum stem + the chart's tempo map -> DrumNet (small neural network) -> likely hits per drum lane
  hits -> snapped to the chart's beats (16ths, triplets or 32nds, chosen beat by beat)
       -> tidied to drum charting conventions (conventions())
  Expert -> Reducer (a second small network) -> Hard, Medium and Easy

Both networks were trained on human-made pro drums charts and their drum stems, so they pick up
the usual conventions along with the sounds: hi-hat on yellow, ride on blue, crashes on green,
toms high to low on yellow, blue and green, which hits lower difficulties keep. Their weights
are in weights/drums.pt.

Used by the review page for staged songs with no drums charted: add_drums() charts them and
re-assembles the split with drums.ogg. Nothing in the song folder changes until it's committed.

A hit, here and in the editor: (tick, lane), with lanes KICK, SNARE, the cymbals YC BC GC and
the toms YT BT GT; KICK2 is a kick only played with two pedals ("Expert+").
"""

from pathlib import Path

import numpy as np

import chartdoctor
import chartfile
import stemsplit

KICK, SNARE, YC, BC, GC, YT, BT, GT, KICK2 = range(9)
LANES = 8  # lanes the network hears (a KICK2 is decided afterwards)
SR, HOP, MELS = 44100, 441, 96  # 10 ms frames
WEIGHTS = Path(__file__).resolve().parent / "weights" / "drums.pt"
THRESHOLD = [0.4, 0.6, 0.65, 0.65, 0.6, 0.5, 0.5, 0.45]  # how sure the network must be of a hit, by lane
MAX_OFFSET = 0.04  # largest constant difference between the chart's beats and the drum hits to allow for
TRACK = "PART DRUMS"
TOM_MARKER = {YT: 110, BT: 111, GT: 112}
OVERDRIVE, FILL = 116, range(120, 125)
DOUBLE_KICK = 95
COLOR = {KICK: 0, SNARE: 1, YC: 2, BC: 3, GC: 4, YT: 2, BT: 3, GT: 4, KICK2: 0}  # lane -> gem number


# ---------------------------------------------------------------- networks

def _networks():
    import torch.nn as nn
    import torch

    class DrumNet(nn.Module):
        """Log-mel spectrograms (2 window sizes) + beat position, per 10 ms frame -> the 8 lanes."""

        def __init__(self, ch=(32, 64, 96), hid=160, ncls=LANES, extra=6):
            super().__init__()
            layers, i = [], 2
            for c in ch:
                layers += [nn.Conv2d(i, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                           nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                           nn.MaxPool2d((1, 3)), nn.Dropout(0.15)]
                i = c
            self.conv = nn.Sequential(*layers)
            self.fc = nn.Sequential(nn.Linear(i * 3, 256), nn.ReLU(), nn.Dropout(0.25))
            self.rnn = nn.GRU(256 + extra, hid, 2, batch_first=True, bidirectional=True, dropout=0.25)
            self.out = nn.Linear(hid * 2, ncls)

        def forward(self, x, e):
            h = self.fc(self.conv(x).permute(0, 2, 1, 3).flatten(2))
            return self.out(self.rnn(torch.cat([h, e], -1))[0])

    class Reducer(nn.Module):
        """Expert hits in order -> which gems stay on Hard, Medium and Easy."""

        def __init__(self, f=25, h=96):
            super().__init__()
            self.i, self.o = nn.Linear(f, h), nn.Linear(2 * h, 15)
            self.r = nn.GRU(h, h, 2, batch_first=True, bidirectional=True, dropout=0.2)

        def forward(self, x):
            return self.o(self.r(torch.relu(self.i(x)))[0])

    return DrumNet, Reducer


_loaded = {}


def _load(name, dev="cpu"):
    if name not in _loaded:
        import torch
        net = dict(zip(("drumnet", "reducer"), _networks()))[name]()
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in
                             torch.load(str(WEIGHTS), map_location="cpu", weights_only=True)[name].items()})
        _loaded[name] = net.eval()
    return _loaded[name].to(dev)


def available():
    """(True, "") if drum charting can run here, else (False, reason)."""
    import importlib
    if not WEIGHTS.exists():
        return False, "the drum charting weights (weights/drums.pt) are missing; download the program again"
    try:
        for name in ("torch", "torchaudio.transforms", "librosa"):
            importlib.import_module(name)
    except ImportError as e:
        return False, f"drum charting needs packages this setup doesn't have ({e}); run the launcher again to update"
    return True, ""


# ---------------------------------------------------------------- listening

def features(audio, sr):
    """uint8 [frames, 2, mels] for audio shaped [samples, channels]."""
    import librosa
    import torch
    import torchaudio
    x = np.asarray(audio, dtype=np.float32).mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    x = torch.from_numpy(x)
    mel = torch.stack([torchaudio.transforms.MelSpectrogram(SR, n_fft=2048, win_length=w, hop_length=HOP, f_min=30,
                                                            f_max=18000, n_mels=MELS, power=1.0)(x) for w in (768, 2048)])
    db = 20 * torch.log10(mel + 1e-5)
    db -= torch.quantile(db[0].flatten()[::37], 0.995)
    return (((db + 70) / 90).clamp(0, 1) * 255).byte().permute(2, 0, 1).numpy()


class Grid:
    """The chart's tempo map: seconds <-> ticks, and where in its beat and bar a time falls."""

    def __init__(self, mid):
        self.tpb = mid.ticks_per_beat
        self.tempos, self.sigs = chartdoctor.tempo_map(mid)
        self._t = np.array([t for t, _ in self.tempos], float)
        self._us = np.array([u for _, u in self.tempos], float)
        self._s = np.concatenate([[0], np.cumsum(np.diff(self._t) / self.tpb * self._us[:-1] / 1e6)])
        self._st = np.array([t for t, _, _ in self.sigs], float)
        self._bar = np.array([self.tpb * 4 * n / d for _, n, d in self.sigs])

    def sec(self, tick):
        tick = np.asarray(tick, float)
        i = np.maximum(np.searchsorted(self._t, tick, side="right") - 1, 0)
        return self._s[i] + (tick - self._t[i]) / self.tpb * self._us[i] / 1e6

    def tick(self, sec):
        sec = np.asarray(sec, float)
        i = np.maximum(np.searchsorted(self._s, sec, side="right") - 1, 0)
        return self._t[i] + (sec - self._s[i]) * 1e6 / self._us[i] * self.tpb

    def in_bar(self, tick):
        """(ticks into the bar, bar length in ticks)."""
        tick = np.asarray(tick, float)
        i = np.maximum(np.searchsorted(self._st, tick, side="right") - 1, 0)
        return (tick - self._st[i]) % self._bar[i], self._bar[i]

    def phases(self, frames):
        ticks = self.tick(np.arange(frames) * HOP / SR)
        pos, bar = self.in_bar(ticks)
        be, ba = (ticks / self.tpb) % 1 * 2 * np.pi, pos / bar * 2 * np.pi
        return np.stack([np.sin(be), np.cos(be), np.sin(2 * be), np.cos(2 * be), np.sin(ba), np.cos(ba)], -1).astype(np.float32)


def listen(feats, grid, dev):
    """How likely a hit is, per 10 ms frame and lane."""
    import torch
    net, x = _load("drumnet", dev), torch.from_numpy(feats)
    e, out, n = torch.from_numpy(grid.phases(len(feats))), [], len(feats)
    with torch.inference_mode():
        for a in range(0, n, 6000):  # a minute at a time with 3 s of context either side
            lo, hi = max(0, a - 300), min(n, a + 6300)
            o = net(x[lo:hi].to(dev).float().permute(1, 0, 2)[None] / 255, e[lo:hi].to(dev)[None])[0]
            out.append(torch.sigmoid(o[a - lo:min(a + 6000, n) - lo]).float().cpu())
    _loaded["drumnet"].to("cpu")
    del net, o
    if dev == "cuda":
        torch.cuda.empty_cache()  # the next split needs that memory
    return torch.cat(out).numpy()


def peaks(prob, thresholds=THRESHOLD):
    """[(seconds, lane, how sure)] where the likelihood peaks, between frames."""
    out = []
    for k, th in enumerate(thresholds):
        p = prob[:, k]
        for i in np.where((p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]) & (p[1:-1] > th))[0] + 1:
            a, b, c = p[i - 1], p[i], p[i + 1]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0
            out.append(((i + float(np.clip(shift, -0.5, 0.5))) * HOP / SR, k, float(b)))
    return sorted(out)


# ---------------------------------------------------------------- onto the beat

def song_offset(found, grid):
    """Constant seconds between the drum hits and the chart's 16ths (hits late: positive)."""
    if len(found) < 30:
        return 0.0
    t = np.array([f[0] for f in found])
    best = (np.inf, 0.0)
    for off in np.arange(-MAX_OFFSET, MAX_OFFSET + 1e-9, 0.004):
        tk = grid.tick(t - off)
        step = grid.tpb / 4
        err = np.abs(grid.sec(np.round(tk / step) * step) - (t - off))
        score = np.minimum(err, 0.03).mean() + abs(off) * 0.02
        best = min(best, (score, float(off)))
    return best[1]


# Ways to divide a beat, and how much better than plain 16ths each must fit the hits to be used.
DIVISIONS = ((4, 0.0), (6, 0.9), (8, 1.6), (12, 4.0))


def snap(found, grid, offset=0.0):
    """{tick: {lane: how sure}}: every hit on a subdivision of its beat that fits the hits around it."""
    beats = {}
    for t, lane, p in found:
        tk = max(0.0, float(grid.tick(t - offset)))
        beats.setdefault(int((tk + grid.tpb / 16) // grid.tpb), []).append((tk, t - offset, lane, p))
    out = {}
    for b, hits in beats.items():
        start, best = b * grid.tpb, None
        for div, penalty in DIVISIONS:
            step = grid.tpb / div
            cells = [int(round((tk - start) / step)) for tk, *_ in hits]
            err = np.abs(grid.sec(np.array([start + c * step for c in cells])) - np.array([h[1] for h in hits]))
            cost = float(np.sum(np.minimum((err / 0.018) ** 2, 4) * [h[3] for h in hits])) + penalty
            lanes = [(c, h[2]) for c, h in zip(cells, hits)]
            cost += 1.5 * (len(lanes) - len(set(lanes)))  # two hits of a lane squeezed onto one line
            if best is None or cost < best[0]:
                best = (cost, step, cells)
        for (_, _, lane, p), c in zip(hits, best[2]):
            at = out.setdefault(int(round(start + c * best[1])), {})
            at[lane] = max(p, at.get(lane, 0))
    return out


def conventions(hits, grid):
    """Tidy snapped hits into something a drummer can play, the way charts are written.

    - a colour is a cymbal or a tom, never both at once (the more likely one stays);
    - two hands: at most two gems besides the kick;
    - nothing closer together than a hand or foot can manage (32nds at fast tempos);
    - kicks too fast for one pedal become double kicks (Expert+)."""
    out = {}
    last = {}
    for tick in sorted(hits):
        at = dict(hits[tick])
        for cym, tom in ((YC, YT), (BC, BT), (GC, GT)):
            if cym in at and tom in at:
                del at[cym if at[cym] < at[tom] else tom]
        hands = sorted((k for k in at if k != KICK), key=lambda k: -at[k])
        for k in hands[2:]:
            del at[k]
        now = float(grid.sec(tick))
        for k in list(at):
            prev = last.get(k)
            if prev is not None and now - prev[0] < (0.07 if k == KICK else 0.045):
                if prev[2] >= at[k]:
                    del at[k]
                    continue
                out[prev[1]].pop(k, None)
            last[k] = (now, tick, at[k])
        out[tick] = at
    result, kicks = [], []
    for tick in sorted(out):
        for k in sorted(out[tick]):
            if k == KICK:
                now = float(grid.sec(tick))
                fast = len(kicks) >= 2 and now - kicks[-1][0] < 0.125 and kicks[-1][0] - kicks[-2][0] < 0.125
                second = fast and not kicks[-1][1]
                kicks.append((now, second))
                result.append((tick, KICK2 if second else KICK))
            else:
                result.append((tick, k))
    return result


def transcribe(audio, sr, mid, dev=None):
    """Expert hits for a drum stem on the chart's tempo map. Returns (hits, report)."""
    import torch
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = Grid(mid)
    found = peaks(listen(features(audio, sr), grid, dev))
    offset = song_offset(found, grid)
    hits = conventions(snap(found, grid, offset), grid)
    sure = float(np.mean([p for *_, p in found])) if found else 0.0
    off = [abs(float(grid.sec(np.round(grid.tick(t - offset) / (grid.tpb / 4)) * (grid.tpb / 4))) - (t - offset)) for t, *_ in found]
    return hits, {"offset_ms": round(offset * 1000), "sure": round(sure, 2),
                  "on_beat": round(float(np.mean(np.array(off) < 0.025)), 2) if off else 0.0}


# ---------------------------------------------------------------- lower difficulties

def _reducer_input(ticks, lanes, grid):
    """Features per tick; lanes: per tick, the set of lanes hit."""
    sec, t = grid.sec(ticks), np.array(ticks, float)
    colors = [{COLOR[k] for k in s} for s in lanes]
    f = [[float(c in s) for s in colors] for c in range(5)]
    f += [[float(tom in s) for s in lanes] for tom in (YT, BT, GT)]
    d = np.diff(sec, prepend=sec[0] - 2, append=sec[-1] + 2)
    f += [np.log2(np.clip(d[:-1], .03, 4)), np.log2(np.clip(d[1:], .03, 4))]
    ph = (t / grid.tpb) % 1
    f += [(np.abs((ph - s + .5) % 1 - .5) < .02).astype(float) for s in (0, .5, .25, .75, 1 / 3, 2 / 3)]
    beat = grid.in_bar(t)[0] / grid.tpb
    f += [(np.abs(beat - b) < .02).astype(float) for b in range(4)]
    for c in range(5):  # time since the last hit of each colour
        last, v = -9.0, []
        for i, s in enumerate(colors):
            v.append(np.log2(np.clip(sec[i] - last, .03, 4)))
            last = sec[i] if c in s else last
        f.append(v)
    return np.array(f, dtype=np.float32).T


# The shortest gap between two hits of a kick / of the hands, in seconds, by difficulty.
KICK_GAP, HAND_GAP = {2: 0.16, 1: 0.3, 0: 0.4}, {2: 0.11, 1: 0.2, 0: 0.3}


def reduce(hits, grid):
    """{difficulty 2, 1, 0: hits} from Expert hits: the gems the Reducer keeps, made playable.

    Easy and Medium never ask for three gems at once, and Easy has no kick together with two hands."""
    import torch
    by_tick = {}
    for tick, lane in hits:
        if lane != KICK2:
            by_tick.setdefault(tick, set()).add(lane)
    ticks = sorted(by_tick)
    if not ticks:
        return {2: [], 1: [], 0: []}
    with torch.inference_mode():
        p = torch.sigmoid(_load("reducer")(torch.from_numpy(
            _reducer_input(ticks, [by_tick[t] for t in ticks], grid))[None]))[0].numpy()
    out, sec = {}, grid.sec(ticks)
    for k, d in enumerate((2, 1, 0)):
        notes, last = [], {}
        for i, t in enumerate(ticks):
            sure = {lane: float(p[i, k * 5 + COLOR[lane]]) for lane in by_tick[t]}
            keep = sorted((lane for lane in sure if sure[lane] > 0.5), key=lambda lane: -sure[lane])
            keep = keep[:3 if d == 2 else 2]
            for lane in keep:
                foot = lane == KICK
                prev, gap = last.get(foot), (KICK_GAP if foot else HAND_GAP)[d]
                if prev is not None and 1e-6 < sec[i] - prev < gap:
                    continue
                last[foot] = sec[i]
                notes.append((t, lane))
        out[d] = sorted(notes)
    return out


# ---------------------------------------------------------------- writing

def _overdrive(mid, ticks):
    """Overdrive phrases for the drums: the guitar's (else the bass's or keys') where the drums play."""
    for name in ("PART GUITAR", "PART BASS", "PART KEYS", "PART VOCALS"):
        tr = next((t for t in mid.tracks if t.name.strip().upper() == name), None)
        if tr is None:
            continue
        spans, start = [], None
        for t, m in chartdoctor._absolute(tr):
            if m.type in ("note_on", "note_off") and m.note == OVERDRIVE:
                if m.type == "note_on" and m.velocity:
                    start = t
                elif start is not None:
                    spans.append((start, t))
                    start = None
        spans = [(a, b) for a, b in spans if np.sum((ticks >= a) & (ticks < b)) >= 4]
        if spans:
            return spans
    return []


def _bars(grid, end):
    bars, tick = [], 0
    while tick <= end:
        bars.append(tick)
        tick += int(round(float(grid.in_bar(tick)[1])))
    return bars


def _fills(hits, grid, overdrive):
    """Fill lanes (where overdrive is activated): the bar before a downbeat with a kick, clear of overdrive
    phrases. Harmonix has one about every four bars; a crash is the best place, but without one
    for a while any kick, then any hit, will do, so overdrive can always be used."""
    at = {}
    for t, lane in hits:
        at.setdefault(t, set()).add(lane)
    bars = _bars(grid, hits[-1][0] if hits else 0)
    out, last = [], 0
    for i in range(4, len(bars)):
        here = at.get(bars[i], set())
        since = i - last
        good = KICK in here and (here & {GC, BC} or since >= 6) or here and since >= 8
        if since < 4 or not good:
            continue
        a, b = bars[i - 1], bars[i]
        if sum(a <= t < b for t in at) < 3 or any(s < b and e > a for s, e in overdrive):
            continue
        out.append((a, b))
        last = i
    return out


def drum_track(difficulties, overdrive=(), fills=(), length=None):
    """PART DRUMS from {difficulty 0-3: hits}."""
    ev = chartfile._Events()
    length = length or 60
    for d, hits in difficulties.items():
        for t, lane in hits:
            if lane == KICK2:
                if d == 3:
                    ev.note(t, t + length, DOUBLE_KICK)
                continue
            ev.note(t, t + length, chartfile.GEM_BASE[d] + COLOR[lane])
    for t, lane in sorted({h for hits in difficulties.values() for h in hits if h[1] in TOM_MARKER}):
        ev.note(t, t + length, TOM_MARKER[lane])
    for a, b in overdrive:
        ev.note(a, b, OVERDRIVE)
    for a, b in fills:
        for n in FILL:
            ev.note(a, b, n)
    return ev.track(TRACK)


def difficulty_rating(hits, grid):
    """song.ini's diff_drums (0-6) from how busy the Expert chart is."""
    if len(hits) < 2:
        return 0
    t = grid.sec(np.array(sorted({h[0] for h in hits})))
    n = np.array([np.sum((t >= a) & (t < a + 10)) for a in t[::8]]) / 10
    return int(np.clip(np.digitize(np.percentile(n, 75), [2.2, 3.2, 4.2, 5.3, 6.5, 8.5]), 0, 6))


def put_track(mid, track):
    """Replace (or add) a track by name."""
    name = track.name.strip().upper()
    i = next((i for i, t in enumerate(mid.tracks) if t.name.strip().upper() == name), None)
    if i is None:
        mid.tracks.insert(1, track)
    else:
        mid.tracks[i] = track


def chart(drum_audio, sr, mid, log=print):
    """Add PART DRUMS to mid (a mido.MidiFile, changed in place). Returns a report."""
    log("listening to the drums")
    hits, report = transcribe(drum_audio, sr, mid)
    if len(hits) < 20:
        raise ValueError("there are hardly any drums to hear in this song's drum stem, so there's nothing to chart")
    log("writing the drum chart")
    grid = Grid(mid)
    lower = reduce(hits, grid)
    ticks = np.array(sorted({h[0] for h in hits}))
    overdrive = _overdrive(mid, ticks)
    fills = _fills(hits, grid, overdrive)
    put_track(mid, drum_track({3: hits, **lower}, overdrive, fills, max(1, mid.ticks_per_beat // 8)))
    counts = {d: len(n) for d, n in ((3, hits), *lower.items())}
    return {**report, "notes": len(hits), "counts": counts, "overdrive": len(overdrive), "fills": len(fills),
            "rating": difficulty_rating(hits, grid)}


# ---------------------------------------------------------------- staged songs

def add_drums(staged, log=print, credit=None):
    """Chart drums for a staged split, then re-assemble it with drums.ogg split out. Returns the manifest."""
    import vocals
    ok, why = available()
    if not ok:
        raise ValueError(why)
    staged = Path(staged)
    m = stemsplit.read_manifest(staged)
    path = staged / "raw" / "drums.ogg"
    if not path.exists():
        raise ValueError("the model produced no drum track for this song")
    audio, sr = stemsplit.read_audio(path)
    source = vocals.ChartSource(vocals.current_chart(staged, m))
    report = chart(audio, sr, source.mid, log)
    source.save(staged / vocals.CHART_DIR, {"diff_drums": report["rating"], "pro_drums": "True"}, credit)
    log("re-assembling the split with drums")
    return vocals.add_part(staged, m, "drums", report)


def worth_charting(report):
    """True when a new split has no drums charted but its drum stem isn't near-silent."""
    return (report.get("charted", {}).get("drums") is False
            and report["stems"].get("drums", {}).get("level_db", -99) > stemsplit.SILENCE_DB)
