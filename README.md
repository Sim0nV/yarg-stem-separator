# yarg-stem-separator

> **This is a personal, modified fork** of
> [sidasta/yarg-stem-separator](https://github.com/sidasta/yarg-stem-separator), which is where the
> original program comes from. I changed it for my own use and have run many of my own songs through it.
> It isn't an official version, so problems you find here may not exist in the original. See
> [what's different](#changes-from-the-original).

Splits single-file YARG / Clone Hero songs (`song.ogg`, `.opus`, `.mp3` or `.wav`) into instrument stems
(`vocals`, `guitar`, `rhythm` (bass), `drums`, `keys`) with the BS-Roformer-SW model,
lets you listen and choose, then writes the result into the song folder (undoable).

**New: automatic drum charts, and a chart editor for drums, vocals and lyrics.** Songs with no
drums charted get a pro drums chart from their separated drum track, on all four difficulties.
Any song's drums, sung notes and lyric timing can then be fixed on the page while you listen.
Like the vocal charts, the drums are a starting point: **check them before playing**. See
[Songs with no drums charted](#songs-with-no-drums-charted) and
[Chart editor](#chart-editor-drums-vocals-and-lyrics).

**New in v0.5.0: the chart doctor (experimental).** For guitar and bass charts that don't
feel right in game, such as a riff charted as two frets alternating or Hard copied from
Expert. It shows the chart against the separated stem and lets you adjust notes. It's for
**adjusting existing charts, not charting songs from scratch**, and it's best used **after
you've played the song in game** and know what you'd change.
See [Chart doctor](#chart-doctor-experimental).

**Since v0.3.0: vocal charting from lyrics.** Songs whose chart has no vocals can get a
vocal chart: paste the lyrics, and they're lined up with the separated vocal track and
turned into notes at the sung pitch. It's a quick starting point, **not as accurate as
charting by hand**, so check it and fix it in the [chart editor](#chart-editor-drums-vocals-and-lyrics).
See [Songs with no vocals charted](#songs-with-no-vocals-charted). This also works for
`notes.chart` songs (converted to `notes.mid`), including ones already committed.

![Review page: per-track mute/solo, chart notes vs audio timelines, and commit/variant controls](docs/review-page.webp)

- Only instruments with notes in the chart (`notes.mid` or `notes.chart`) get a stem,
  unless `song.ini` marks them as not charted (difficulty -1); the new `song.ogg` is
  everything else, so all files played together reproduce the original.
- Nothing in your library changes until you press **Commit**.
- It only works on audio you already have; it doesn't download songs or audio of any kind.
- Runs on Windows and Linux. The separation is done by an AI model, which is fastest on a
  graphics card (see [Hardware](#hardware)); any PC can use the slower CPU-only mode.
- Works with song folders whose audio is `song.ogg`, `song.opus`, `song.mp3` or `song.wav`.
  New tracks are always written as `.ogg`. Most testing has been on `.ogg` songs.
  `.sng` packages holding one such file (and no stems) are found by the scan too.
- Rock Band CON packages are supported when they hold a single song whose audio is
  **unencrypted** and is one full mix in the backing track (common for customs that
  aren't multitrack). Encrypted CON audio is never decrypted; those, multi-song packs and
  CONs that already have separate tracks are skipped and listed on the page with the
  reason, so you can see which ones need handling elsewhere.

## Changes from the original

This fork starts from the original's v0.5.1. Each change is described in its own
[pull request](https://github.com/Sim0nV/yarg-stem-separator/pulls?q=is%3Apr) in this fork, and `main` has all of them.

**Finding and opening songs**
- [Open any one song folder](#opening-one-song-folder), including `.sng` files, to split it or chart its vocals.
- The library scan also finds `.sng` packages and [extracted CON folders](#con-packages).
- Songs already committed can be split again, or have their vocals charted again.
- [Songs charted by Harmonix or Neversoft](#songs-charted-by-harmonix-or-neversoft) are never split.

**Lead and backing vocals**
- Backing vocals can be moved from `vocals.ogg` into `song.ogg`, so they keep playing when the singer misses.
- [New songs](#backing-vocals-in-new-songs) are checked for backing vocals automatically, and committed songs can be too.
- Which parts are lead or backing can be edited on two zoomable lanes before committing.

**Charting**
- [Automatic pro drum charts](#songs-with-no-drums-charted) for songs with none.
- A [chart editor](#chart-editor-drums-vocals-and-lyrics) for drums, vocals and lyrics, with spoken notes and a
  list of places worth checking.
- Lyrics are lined up with a more accurate (English-only) model, and the pitch follows the lead singer.

## CON packages

The scan recognises CON files by their header (any file name), and extracted CONs: a
folder holding `songs/songs.dta` with the `.mogg` and `.mid` beside it (the layout YARG
also plays, often under a `_YARG` folder). These are handled exactly like a CON file; when
the new `Artist - Title` folder has the extracted folder's own name, it takes its place,
and undo puts the extracted folder back. A usable one is staged
like any other song: the backing audio, chart (`notes.mid`), a `song.ini` built from its
`songs.dta` and the album art are extracted into `staging/_con/`. Nothing changes in the
library until you commit. Then:

- a folder `Artist - Title` is created next to the CON with the stems, chart, `song.ini`
  and `album.png`;
- the CON file (or extracted folder) is moved to `con-backups/` (next to `staging/`, outside your library) so
  YARG doesn't list the song twice;
- **Undo** moves the CON back and removes the files the conversion created.

Difficulties in `song.ini` are mapped from the CON's Rock Band difficulty ratings.

## Quick start

1. **Download:** [click here to download the latest version as a ZIP](https://github.com/Sim0nV/yarg-stem-separator/archive/refs/heads/main.zip)
   (or, on this page, click the green **Code** button, then **Download ZIP**).
   Right-click the ZIP, choose **Extract All…**, and put the folder somewhere
   *outside* your YARG songs folder (e.g. `Documents`). Don't run it from inside the ZIP.
2. Double-click **`Start Stem Separator.bat`** in the extracted folder. If Windows shows a
   security warning (it does for any downloaded script), choose **Run**, or on a
   "Windows protected your PC" screen click **More info**, then **Run anyway**.
   The first run sets up everything it needs (a few GB, several minutes); after that it
   starts in seconds. Your browser opens at http://localhost:8765/. Keep the black window
   open while you use it; close it to stop. Running the .bat again while it's open just
   reopens the page.
3. In **⚙ Library & splitting**, add your song folder (Browse… or paste a path), then
   **Start splitting**. Progress shows on the page; you can review finished songs while
   it runs, and stop/start any time. It carries on where it left off, and later runs only
   pick up new songs. The separation model (~300 MB) downloads on the first split.

**What the first run installs, and where:** the .bat uses [uv](https://docs.astral.sh/uv/)
to set up Python and the packages. If uv isn't installed, it downloads a private copy
from uv's official GitHub release (checksum-verified) into the `tools` folder, and keeps
Python and its download cache there too, so nothing is installed system-wide and
**uninstalling is just deleting the folder**. (If you already have uv, it's used as normal.)
If you move the folder later, the .bat notices and quickly rebuilds its setup.

## Hardware

The launcher detects your hardware and installs the matching version automatically:

| Hardware | Speed (4-minute song) | Status |
|---|---|---|
| **NVIDIA** graphics card | ~45 seconds | Tested (Windows); Linux untested |
| **AMD Radeon** on Linux (recent RX 7000 / RX 9000) | GPU speed | Untested — uses PyTorch's official ROCm build |
| **AMD Radeon** on Windows (recent RX 7000 / RX 9000) | GPU speed | **Experimental, untested** — uses AMD's PyTorch for Windows; needs AMD driver 26.2.2 or newer; no vocal or drum charting |
| No supported graphics card (CPU only) | ~10–15 minutes | Tested (Windows); Linux checked automatically on every launcher change |

If an AMD card is found but can't be used (older card or driver), the CPU version is
installed instead, because AMD's build is very slow without a working GPU. The
**Library & splitting** page shows what it's running on. If you try the AMD or Linux
routes, please report how it goes in the GitHub issues.

The Linux launcher is checked by a [GitHub Actions smoke test](.github/workflows/linux-smoke-test.yml)
on a clean Ubuntu machine: it sets itself up from scratch (CPU mode), starts the page and
splits a short generated clip. It runs whenever the launcher or setup script changes, and
can be run by hand from the repository's **Actions** tab.

To force a choice, set `STEMSEP_DEVICE` to `nvidia`, `amd` or `cpu` before the first run
(e.g. `set STEMSEP_DEVICE=cpu` in a Command Prompt, then run the .bat from it). To switch
later, delete the `.venv` folder and run the launcher again.

### Linux

Download and extract as above (outside your songs folder), then from a terminal:

```bash
./start-stem-separator.sh          # or: bash start-stem-separator.sh
```

It does the same as the .bat (needs `curl`, `tar` and `sha256sum`, which most distros
have). For AMD cards, the ROCm driver must already be installed (AMD supports Ubuntu
22.04/24.04).

## Reviewing

- **Needs a closer listen**: songs where a charted part is mostly missing from its stem
  (the model put it in "other"); the reason is shown. With *prepare a variant for flagged
  songs* on (default), a "fill from other + gated song" version is already built for these.
  **Ready to review**: everything else.
- Listen with mute/solo, **A** to switch to the original, hold **M** to "miss" guitar.
  Timelines show charted notes (purple) against what's audible in each stem (green).
- **Make a variant**: *fill from other* gives a charted instrument the model's unclassified
  audio while it's charted (for processed guitars and synth keys). *Gate song.ogg*
  mutes leftover echoes and moves them into the instruments (full mix unchanged); don't
  use it when song.ogg holds real uncharted music.
  *Backing vocals into song.ogg* (optional, for songs with charted vocals) splits the vocal
  stem into lead and backing vocals with a second model (`mel_band_roformer_karaoke_becruily`,
  a one-time 1.7 GB download). vocals.ogg keeps only the lead singer and the harmonies move
  to song.ogg, so they keep playing when you miss. Doubled leads and close harmonies don't
  always split cleanly: check *vocals: lead* and *vocals: backing* under Raw model outputs.
- **Commit this version** (the plain split or any variant) adds the stems to the song folder,
  renames the original audio to `song.<ext>.orig` (e.g. `song.mp3.orig`), and writes `stemsplit-commit.json` listing
  what was added. **Skip song** leaves the folder untouched. Both clear that song's
  staged files and move on to the next song.
- **Commit all unflagged songs** (under Library & splitting) commits the plain split of
  every song in "Ready to review" at once, except songs with no vocals charted (see below).
- Committed songs can be **undone** from the page: the added files are removed and
  the original song audio (and chart, if vocals were added) is restored. After committing,
  rescan songs in YARG.

### Songs charted by Harmonix or Neversoft

These are never split, and neither are their backing vocals: they come with real separate
tracks. Harmonix songs are known by their charter credit, or for CONs by the Rock Band game they came
from. Neversoft songs are known by their charter credit, only from games with vocals: songs from
Guitar Hero III and Aerosmith can still be split. If the credit is there but the game isn't
named (the `icon` or `source` in song.ini), it goes by whether the song has a vocal part.

### Backing vocals in new songs

With *Check new songs for backing vocals* on (default), each newly split song's vocals are
sampled for backing vocals. If it likely has them, a version with the lead in vocals.ogg and
the backing vocals in song.ogg is prepared next to the plain split, and the song is listed under
*Backing vocals to review* instead of *Ready to review*. There you can fix it under **Edit lead and
backing** before committing (see below for how edits work), or commit the plain split listed below it.
The *Commit all* buttons leave these songs for you. The stems with the vocals together
are kept in the song folder, so the backing vocals can be put back or edited again after committing.
On the command line, `queue --no-backing` turns this off.

### Backing vocals in committed songs

*Library & splitting → Backing vocals in committed songs → Check committed songs* runs the
lead/backing model on about 45 seconds of each committed song's vocals.ogg (the loudest part
of each third of the song; about 10 seconds per song on a GPU) and lists the songs that likely
have backing vocals as well as the lead. Nothing in your song folders changes. It can be
stopped and carried on later, and only looks at a song again if its vocals.ogg changes.

Songs that only just miss being likely (backing vocals 10 to 13 dB below the whole vocal track) are
listed as **Possibly have backing vocals**, the ones with a second harmony part in their chart first. The
check only hears the loudest parts, where the lead can drown out the backing vocals. Open one and choose
**Prepare for review** to listen; they aren't prepared with the likely ones. Songs whose backing vocals
were already moved aren't listed.

**Prepare N likely songs for review** then splits each of those songs' vocals.ogg (about 30
seconds per song) into staging, without touching the song folders. They appear under
*Backing vocals to review* on the left: listen (solo Vocals for the lead; under Raw model
outputs, *vocals: backing* is what moves to song.ogg), then **Commit** or **Discard** each one.
Splits where the lead goes missing in much of the charted singing are flagged: the model
probably took lead singing for backing there. **Commit all unflagged** commits the rest
without listening (and flagged ones you've edited).

Where the model got it wrong, fix it under **Edit lead and backing** on the review screen.
It shows the lead and the backing vocals in a lane each, with your edits applied; click
anywhere to jump there. Zoom in with the + button or Ctrl+wheel to see single words, and move along
with the scrollbar or Shift+wheel. Drag across the lanes (or click a charted vocal phrase; shift-click
adds the next one) and choose **All to lead** (everything sung there stays in vocals.ogg), **All to backing**
(everything goes to song.ogg), **Swap** (the model's backing becomes the lead there, and the
other way round) or **Model's split**. You hear the result straight away in *Split stems*, and
commit writes exactly that. Edits are saved with the prepared split. They work on stretches of
time: where the lead and a harmony sing at once, both go one way, or swap.

Songs whose backing vocals were already moved can be edited again: **Edit again** on the song's
page, or **Prepare N moved songs to edit again** for all of them (unedited ones first). Each is
split again from its kept `vocals.ogg.prebacking` and `song.ogg.prebacking`, starting with the
edits it was committed with (edits committed before this existed weren't saved). Committing it
replaces vocals.ogg and song.ogg and leaves the `.prebacking` originals as they are, so putting
them back still works. *Commit all unflagged* leaves these for you to listen to.

On a committed song's page, **Prepare for review** stages one song the same way, and
**Move backing vocals into song.ogg** splits the whole vocals.ogg and commits it straight away
(about a minute): vocals.ogg keeps the lead and the backing vocals are added to song.ogg. The
two files as they were stay in the folder as `vocals.ogg.prebacking` and `song.ogg.prebacking`
(not `.ogg`, so YARG doesn't play them). **Put the backing vocals back** restores them exactly,
and undoing the whole commit removes everything as before. Duets can be flagged too: the model
may take the second singer for backing vocals, so listen before moving those. Not available
for `.sng` packages yet.

### Songs with no vocals charted

> **Accuracy:** this is automatic charting, so expect mistakes: notes can land slightly
> early or late, fast or held syllables may be split oddly, and pitch can be off where the
> singing is breathy, heavily effected or doubled. It gets you a playable chart quickly,
> but it isn't as accurate as charting by hand.

If a song's chart has no vocal part, its review page asks whether it's an instrumental.
If it isn't, paste the lyrics and press **Chart vocals**:

- The lyrics are lined up with the separated vocal track, each syllable gets a note at the
  pitch that's sung, and the notes are snapped to the chart's own tempo map as a new
  `PART VOCALS` track (one phrase per lyric line). The split is then rebuilt with
  `vocals.ogg` split out, so you can check the charted notes against the singing on the
  vocals timeline. It takes about two minutes on a GPU.
- Where several voices sing at once, notes follow the lead singer: the lead is split off with the
  backing-vocals model (a one-time 1.7 GB download if you haven't used it yet) and followed wherever
  it's at least as loud as the other voices. Without that model the whole vocal track is used, and
  harmonised choruses may be charted at a lower part's pitch.
- Paste one sung line per line. Labels like `[Chorus]` are ignored; words in
  (parentheses) are treated as backing vocals and left out; write repeats out in full.
- The page lists lines worth checking and stretches of singing with no lyrics (backing
  vocals, "oohs"). It's a solid starting point rather than a hand-made chart: **Edit notes,
  lyrics and timing** opens it in the [chart editor](#chart-editor-drums-vocals-and-lyrics),
  before or after committing.
- Compared with Harmonix's own vocal charts on 15 songs it wasn't tuned on, 85% of words start
  within 50 ms of theirs and 94% within 100 ms, and 65% of their notes are matched in both
  timing and pitch. Shouted and spoken lines do worst: pitch means little there.
- Commit also replaces `notes.mid` and `song.ini` (vocal difficulty set), keeping the
  originals as `notes.mid.orig` and `song.ini.orig`; undo puts them back.
- **`notes.chart` songs:** a `.chart` can't hold sung vocals, so the chart is converted
  to `notes.mid` with the vocals added, and `notes.chart` is kept as `notes.chart.orig`
  (with both in the folder, the game would read only one). If the `.chart` has its own
  lyric events, the lyrics box starts with them; check them against the song. See
  [notes.chart songs](#noteschart-songs) for what the conversion keeps.
- The first time, the lyric alignment model (about 1.2 GB) is downloaded into `models/`.
  It isn't available with AMD's experimental Windows PyTorch, which has no torchaudio.
  Songs whose chart is shifted against the audio by 100 ms or more (`delay` in
  `song.ini`, or the `.chart`'s `Offset`) aren't supported yet.

**Songs committed before their chart could be read** (e.g. `notes.chart` songs split with
an earlier version) may have a `vocals.ogg` but no vocal part. They're listed under
**Committed, no vocals charted**: paste the lyrics, and the vocals are charted from that
`vocals.ogg` and staged for you to listen to. Committing writes only the chart files
(the originals kept as `.orig`, as above). **Remove the charted vocals** takes them back
out, and undoing the song's whole commit removes them too. Each library scan checks
committed songs for this.

### Songs with no drums charted

When a new song's chart has no drums, they're charted from its separated drum track as soon as it
has been split (turn this off with *Chart the drums of new songs that have none charted* in
Library & splitting, or `queue --no-drums`). You can also press **Chart the drums** on its review page.
These songs are listed under *Needs a closer listen*, so *Commit all* leaves them for you to check.

- A small neural network, included in `weights/`, listens for each drum, and every hit is placed on
  the chart's own beats: 16ths, triplets or 32nds, whichever fits that beat.
- It follows the usual conventions: hi-hat on yellow, ride on blue, crashes on green, toms high
  to low on yellow, blue and green (as pro drums, so cymbals and toms are told apart); never more than
  two hands at once; a kick too fast for one pedal becomes a 2x kick that only Expert+ plays.
- Hard, Medium and Easy keep the hits that hand-made charts usually keep. Overdrive follows the song's
  other instruments, and fills come every few bars before a
  downbeat, at a crash where there is one.
- **Accuracy:** on 42 songs it wasn't trained or tuned on, it agrees with the human chart on about 83% of
  hits, exact to the tick: kicks 96%, snares 91%, hi-hat 85%, crashes 71%, ride 58%, but toms only 24–57%.
  So check the toms first, then the cymbals other than the hi-hat.
- Committing replaces `notes.mid` and `song.ini` and keeps the originals as `.orig`; undo puts them back.
  **Remove the generated drums** takes them out again before you commit.

Songs you committed earlier without drums say so on their page: split them again to have the drums charted.

### Chart editor: drums, vocals and lyrics

**🥁 Chart editor** (<http://localhost:8765/editor>) edits the drums and vocals of committed songs, and
of splits still waiting for review. The notes are drawn over the separated track: how loud and sudden
it is for drums, the sung pitch for vocals.

- **Listen** at 25–100% speed with the instrument and everything else on separate volumes, loop a
  range, and tick **Hear the chart** to play the charted notes as clicks or tones over the song.
- **Drums:** click to add a hit, drag to move it in time or to another drum, right-click to remove it,
  or press 1–9 while it plays. Each difficulty can be edited, and Hard, Medium and Easy can be
  made again from Expert. Drag over bars to set overdrive and fills.
- **Vocals:** drag notes to another pitch or time and their ends to change the length; split and join
  notes; type a lyric on any note; split, join and add overdrive to phrases. **Spoken** (**U**) marks the
  selected notes as rap, talking or shouting, scored without pitch; press it again to make them sung.
- **Lyrics out of sync?** **Time phrase from the singing** (the first time in a song takes a minute or so longer) lines the selected phrases up with the vocal
  track again, **Tap in syllables** lets you press T on each one as it plays, and **Line up with the
  audio** moves the selection, everything after a point, or the whole part by milliseconds.
- **Worth checking** lists, and marks in orange, the phrases whose words were hard to hear where they're
  charted, and singing with no notes. Songs charted here from lyrics are checked when you first open them; for
  others press **Find areas to check**. **N** goes to the next one, ready to loop; tick each off once it's right.
- Undo and redo work as usual (Ctrl+Z, Ctrl+Y). **Save** changes only that part in `notes.mid` (inside the
  `.sng` for packages) and keeps the chart from before your first edit as `notes.mid.preedit`;
  **Back to the chart before edits** puts it back. Rescan your songs in YARG afterwards.

For guitar and bass, use the [chart doctor](#chart-doctor-experimental).

### Opening one song folder

**📂 Open a song folder** (under Library & splitting) works on a single song, wherever it is
(it doesn't have to be in a library folder). Browse to the song's folder, or paste its path, and
it says what can be done:

- **Not split yet** (one `song.ogg`/`.opus`/`.mp3`/`.wav`, no stems): **Split this song now**
  splits it straight away and puts it under "Ready to review", like a song from the queue.
  Its chart may have no vocals; then the review page offers to chart them, as above.
- **Has its own stems, including `vocals.ogg`, but no vocal part** (e.g. a multitrack song
  whose chart has the words but no vocal notes): **Chart its vocals…** charts them from that
  `vocals.ogg`. Charting never changes the stems; committing writes only
  `notes.mid` and `song.ini`, keeping the originals as `.orig`, and records that in
  `stemsplit-vocals.json`, so **Remove the charted vocals** puts the folder back as it was.
  These songs are listed under "Opened folders", and under "Opened folders: done"
  once committed. **Remove from this list** takes one off the list without changing the song.
- **Has its own stems, including `vocals.ogg` and `song.ogg`** (a multitrack song): **Split lead and
  backing vocals…** opens the song's page, where **Prepare for review** splits `vocals.ogg` into lead
  and backing vocals. You can listen, edit which parts are which, and commit, as for
  [committed songs](#backing-vocals-in-committed-songs). Only `vocals.ogg` and `song.ogg` change. The
  originals are kept as `.prebacking`, and **Put the backing vocals back** restores them. Not available for
  `.sng` packages, multitrack CON files that haven't been turned into a song folder, or songs charted by
  Harmonix or Neversoft.
- **Already split and charted**: you can do either part again.
  - **Split the stems again** (songs split and committed here) splits the original audio
    (`song.ogg.orig`) again and puts it under "Ready to review". Committing the new split
    swaps the stems the folder has for the new ones, and the original stays kept, so
    **Undo commit** still gives back the original song. **Keep the stems it has** leaves
    the folder as it is.
  - **Chart the vocals again…** (a song with a vocals track whose chart has vocals, charted
    here or by hand) charts them from that track again, for you to check before committing.
    Committing replaces the vocal part; the song's own chart stays kept as `.orig`, so
    **Remove the charted vocals** still puts it back.

  Songs that came with their own stems can't be split again: there's no split of this program's
  to redo. Both buttons are also on the song's page.

The lyrics box starts with the chart's own lyrics when it has some: lyric events in a
`notes.chart`, or in a `notes.mid` whose vocal track has the words but no notes.

**`.sng` files** (single-file songs) can be opened the same way: pick the `.sng` in the
folder browser, paste its path, or open a folder that holds just one. It's unpacked into
`staging/_sng/` to be split or have its vocals charted, and everything above applies, but a
commit rewrites the `.sng` itself instead of a folder: the stems (or new chart) go into it,
and the originals (`song.opus.orig`, `notes.chart.orig`, ...) and the commit record are kept
inside it, so undo gives back a `.sng` with exactly the original contents. A vocals track in
a `.sng` may be `vocals.opus` as well as `vocals.ogg`. To look inside one by hand:

```bash
.venv/Scripts/python.exe sngfile.py "<song>.sng" ["<folder to unpack into>"]
```

### notes.chart songs

Songs charted in `notes.chart` (Moonscraper / Clone Hero format) are read directly: their
notes decide which instruments get a stem and fill the timelines. When vocals are added,
the chart is converted to `notes.mid`. Every note keeps its timing and type (strum, HOPO,
tap, open; cymbal or tom, accent, ghost, 2x kick), along with sustains, star power, solos,
drum fills and sections. This was checked against the original `.chart` files with
[scan-chart](https://github.com/Geomitron/scan-chart) on 20 songs, all identical to
within 0.2 ms. Where `notes.mid` can't say something, `song.ini` gains a setting (for
example `sustain_cutoff_threshold`, so short sustains survive, and song details that were
only in the `.chart`). Two things `notes.mid` can't store: star power and drum fills that
differ per difficulty (every difficulty gets Expert's), and the `.chart`'s lyric events
(replaced by the charted vocals).

To convert a chart by hand:

```bash
.venv/Scripts/python.exe chartfile.py "<song folder>/notes.chart" "<song folder>/notes.mid"
```

It prints any `song.ini` settings to add. Then move `notes.chart` out of the folder.

Songs that already have stems are never touched. Staging takes about 60–90 MB per song
until it is committed or skipped (`staging/`).

## Chart doctor (experimental)

Some custom charts were made with an auto-charter and never played: a three-note riff
charted as two frets alternating, the same note jumping between frets, Hard copied from
Expert. Once a song has stems, the chart doctor can show this and help fix it. Open
<http://localhost:8765/doctor> (there's a **Chart doctor** link on the review page), enter
your songs folder, and pick a song.

> ⚠️ **Experimental, and for adjustments only.** The chart doctor is for fixing parts of an
> existing chart: wrong frets, a few extra or missing notes, sustains, HOPOs. It isn't meant
> for building a chart from scratch; use a full chart editor for that. Drums and vocals have their
> own [chart editor](#chart-editor-drums-vocals-and-lyrics).
>
> **Play the song in game first.** It's strongly recommended that you only change a chart
> after you've actually played it and noticed something worth adjusting. The pitch hints
> and diagnosis can be wrong, especially on distorted guitar, so let your own playing and
> your ears decide, not the tool alone. Every first save keeps the original as
> `notes.mid.orig`, and **Restore the original chart** puts it back.

- **Diagnosis**: how much of the chart sits on two frets, how often the chart changes fret
  when the stem repeats the same note, and whether Hard is a copy of Expert.
- **Timeline**: the stem's pitch (from CREPE) above the Expert notes, with each note drawn at
  the pitch the stem plays there, in its fret colour. Wrong frets are easy to see.
- **Riffs**: parts of the chart that repeat exactly. Each riff's steps are grouped by fret.
  Putting a group on another fret, or clicking a single step's lane, changes every repeat
  straight away. Loop the riff with the band to check it by ear. Above each step is the
  stem's best guess at the note and how many repeats agree. **Suggest frets from pitch**
  puts the lowest guessed note on green; on distorted guitar and power chords the guesses
  are often wrong, so it's only a starting point.
- **Editing**: click an empty spot in a lane to add a note, a note's column in another lane to
  move it (Shift-click builds a chord), drag sideways from a note to set its sustain,
  right-click or Delete to remove it, and H to switch it between HOPO and strum (HOPOs show a
  white dot, taps are hollow). The top lane is open notes. Drag across notes to select them,
  then move them a fret (up/down arrows), a grid step in time (left/right), or delete or
  re-fret them together. With **Snap** on, notes land on the grid, which follows the zoom
  (1/4, 1/8, 1/16...) or can be set (including triplets). Edits to a riff note can apply to
  every repeat. Ctrl+Z / Ctrl+Y undo and redo.
- **Save** rewrites only that instrument's notes in `notes.mid`. Star power, solos, taps,
  events and the other instruments are kept, and the first save keeps `notes.mid.orig`. Your
  charter name (set at the bottom of the doctor's song list, or in Library & splitting) is
  added to song.ini's `charter` and `frets` credits, e.g. `charter = TomGuy,yourname`;
  vocals or drums charted on the review page, or changed in the chart editor, add it to `charter`. It can also rebuild Hard, Medium and Easy from the fixed Expert, with
  fewer notes when they come fast, smaller chords and fewer frets. **Restore the original
  chart** puts `notes.mid.orig` and the song.ini credits back. Rescan your songs in YARG afterwards.

Pitch tracking on distorted guitar can be off by an octave, and chords give it no single
pitch. That's why it suggests and you decide. Only `notes.mid` songs and 5-fret guitar and
bass are supported so far, and only Expert is edited directly (the easier difficulties can
be rebuilt from it, which is a rough first pass). Pitch tracks are cached in `staging/doctor-cache/` (about 1 MB
per stem).

## Manual setup and command line

The launchers do this on first run; to do it by hand:

```bash
uv venv --python 3.12 .venv
.venv/Scripts/python.exe scripts/setup_env.py      # Linux: .venv/bin/python
```

`scripts/setup_env.py` picks the hardware (or uses `STEMSEP_DEVICE`), installs the
matching PyTorch build and the separation packages, and copies ffmpeg into the venv.

The onnxruntime CUDA 13 warnings are harmless (RoFormer runs on PyTorch). Everything the
page does is also available from the command line (on Linux use `.venv/bin/python`):

```bash
.venv/Scripts/python.exe review.py --open                               # the web page
.venv/Scripts/python.exe stemsplit.py queue "D:/Games/YARG"             # split all new songs
.venv/Scripts/python.exe stemsplit.py split "<song folder>"             # one song, no queue
.venv/Scripts/python.exe stemsplit.py remix "staging/<song>" --fill guitar,piano --gate-song
.venv/Scripts/python.exe stemsplit.py remix "staging/<song>" --backing-vocals  # lead-only vocals.ogg
.venv/Scripts/python.exe stemsplit.py undo "<song folder>"
.venv/Scripts/python.exe stemsplit.py bench "<folder that already has real stems>"
```

`bench` mixes a song's real stems, separates the mix, and scores each stem (SDR)
so models can be compared on your own music; results show under "Accuracy tests".
