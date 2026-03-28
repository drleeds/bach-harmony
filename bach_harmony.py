#!/usr/bin/env python3
"""
bach_harmony.py — Generate Bach-inspired four-part SATB harmony MIDI files.

Each chord lasts one full measure (4 beats) in 4/4 time.
Chord progressions are generated via a weighted Markov chain calibrated to
Bach chorale tendencies. Voicings enforce standard SATB voice-leading rules:
no parallel perfect fifths or octaves, no voice crossing, smooth movement,
and leading-tone resolution.

Usage:
    python bach_harmony.py [--bars N] [--key KEY] [--mode M] [--tempo BPM] [--output FILE]

Examples:
    python bach_harmony.py                          # 8 bars, random key
    python bach_harmony.py --bars 16 --key G        # 16 bars, G major
    python bach_harmony.py --bars 4 --key d         # 4 bars, D harmonic minor
    python bach_harmony.py --key f# --output out.mid
    python bach_harmony.py --key C --mode 2         # C Dorian
    python bach_harmony.py --key E --mode 3         # E Phrygian
    python bach_harmony.py --arpeggio                # + arpeggiated file (ascending)
    python bach_harmony.py -a descending             # + arpeggiated file (descending)
    python bach_harmony.py -a alternating            # + arpeggiated file (outside-in)

Modes:
    1 = Ionian (major)        5 = Mixolydian
    2 = Dorian                6 = Aeolian (natural minor)
    3 = Phrygian              7 = Locrian
    4 = Lydian
"""

import argparse
import random
import sys

try:
    from music21 import chord as m21chord
    from music21 import clef as m21clef
    from music21 import key as m21key
    from music21 import meter, note, stream
    from music21 import tempo as m21tempo
except ImportError:
    print("music21 not found. Install with: pip install music21")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Chord vocabulary
# ---------------------------------------------------------------------------

TRIAD_INTERVALS = {
    'M': [0, 4, 7],   # major
    'm': [0, 3, 7],   # minor
    'd': [0, 3, 6],   # diminished
}

# (semitones_from_tonic, quality) for each diatonic chord
MAJOR_CHORDS = [
    (0,  'M'),   # I
    (2,  'm'),   # ii
    (4,  'm'),   # iii
    (5,  'M'),   # IV
    (7,  'M'),   # V
    (9,  'm'),   # vi
    (11, 'd'),   # vii°
]
MAJOR_NAMES = ['I', 'ii', 'iii', 'IV', 'V', 'vi', 'vii°']

# Harmonic minor — V uses the raised 7th (making it a major chord)
MINOR_CHORDS = [
    (0,  'm'),   # i
    (2,  'd'),   # ii°
    (3,  'M'),   # III  (natural 7th as 5th → avoids augmented triad)
    (5,  'm'),   # iv
    (7,  'M'),   # V    (raised 7th as 3rd → dominant major)
    (8,  'M'),   # VI
    (10, 'M'),   # VII  (subtonic)
]
MINOR_NAMES = ['i', 'ii°', 'III', 'iv', 'V', 'VI', 'VII']

# ---------------------------------------------------------------------------
# Markov transition matrices
# Row = current chord index, col = next chord index.
# Weights reflect common Bach chorale motion tendencies.
# ---------------------------------------------------------------------------

MAJOR_TRANSITIONS = [
    # I     ii    iii   IV    V     vi   vii°
    [0.00, 0.15, 0.10, 0.25, 0.30, 0.15, 0.05],  # from I
    [0.05, 0.00, 0.00, 0.10, 0.60, 0.10, 0.15],  # from ii
    [0.10, 0.15, 0.00, 0.20, 0.30, 0.25, 0.00],  # from iii
    [0.20, 0.10, 0.00, 0.00, 0.50, 0.10, 0.10],  # from IV
    [0.60, 0.05, 0.00, 0.05, 0.00, 0.25, 0.05],  # from V
    [0.10, 0.25, 0.15, 0.25, 0.20, 0.00, 0.05],  # from vi
    [0.70, 0.10, 0.00, 0.05, 0.10, 0.05, 0.00],  # from vii°
]

MINOR_TRANSITIONS = [
    # i     ii°   III   iv    V     VI    VII
    [0.00, 0.10, 0.15, 0.25, 0.30, 0.15, 0.05],  # from i
    [0.05, 0.00, 0.00, 0.10, 0.65, 0.10, 0.10],  # from ii°
    [0.10, 0.10, 0.00, 0.20, 0.30, 0.20, 0.10],  # from III
    [0.20, 0.10, 0.00, 0.00, 0.50, 0.10, 0.10],  # from iv
    [0.65, 0.05, 0.00, 0.05, 0.00, 0.20, 0.05],  # from V
    [0.10, 0.20, 0.20, 0.25, 0.20, 0.00, 0.05],  # from VI
    [0.55, 0.10, 0.10, 0.10, 0.10, 0.05, 0.00],  # from VII
]

# ---------------------------------------------------------------------------
# Modal chord vocabularies and transition matrices (modes 1–7)
# ---------------------------------------------------------------------------

MODE_CHORDS = {
    # Mode 1 — Ionian (same as major)
    1: MAJOR_CHORDS,
    # Mode 2 — Dorian: 0 2 3 5 7 9 10
    2: [(0,'m'), (2,'m'), (3,'M'), (5,'M'), (7,'m'), (9,'d'), (10,'M')],
    # Mode 3 — Phrygian: 0 1 3 5 7 8 10
    3: [(0,'m'), (1,'M'), (3,'M'), (5,'m'), (7,'d'), (8,'M'), (10,'m')],
    # Mode 4 — Lydian: 0 2 4 6 7 9 11
    4: [(0,'M'), (2,'M'), (4,'m'), (6,'d'), (7,'M'), (9,'m'), (11,'m')],
    # Mode 5 — Mixolydian: 0 2 4 5 7 9 10
    5: [(0,'M'), (2,'m'), (4,'d'), (5,'M'), (7,'m'), (9,'m'), (10,'M')],
    # Mode 6 — Aeolian (natural minor): 0 2 3 5 7 8 10
    6: [(0,'m'), (2,'d'), (3,'M'), (5,'m'), (7,'m'), (8,'M'), (10,'M')],
    # Mode 7 — Locrian: 0 1 3 5 6 8 10
    7: [(0,'d'), (1,'M'), (3,'m'), (5,'m'), (6,'M'), (8,'M'), (10,'m')],
}

MODE_NAMES = {
    1: ['I',  'ii',  'iii', 'IV',  'V',   'vi',  'vii°'],
    2: ['i',  'ii',  'III', 'IV',  'v',   'vi°', 'VII'],
    3: ['i',  'II',  'III', 'iv',  'v°',  'VI',  'vii'],
    4: ['I',  'II',  'iii', 'iv°', 'V',   'vi',  'vii'],
    5: ['I',  'ii',  'iii°','IV',  'v',   'vi',  'VII'],
    6: ['i',  'ii°', 'III', 'iv',  'v',   'VI',  'VII'],
    7: ['i°', 'II',  'iii', 'IV',  'V',   'VI',  'vii'],
}

MODE_DISPLAY_NAMES = {
    1: 'Ionian', 2: 'Dorian', 3: 'Phrygian', 4: 'Lydian',
    5: 'Mixolydian', 6: 'Aeolian', 7: 'Locrian',
}

# music21 mode strings for Key()
MODE_M21_STRINGS = {
    1: 'major', 2: 'dorian', 3: 'phrygian', 4: 'lydian',
    5: 'mixolydian', 6: 'minor', 7: 'locrian',
}

# Only Ionian and Lydian have a natural leading tone (semitone below tonic)
MODE_HAS_LEADING_TONE = {1: True, 2: False, 3: False, 4: True,
                         5: False, 6: False, 7: False}

MODE_TRANSITIONS = {
    # Mode 1 — Ionian (same as major)
    1: MAJOR_TRANSITIONS,

    # Mode 2 — Dorian: characteristic IV and VII
    2: [
        #  i     ii    III   IV    v     vi°   VII
        [0.00, 0.10, 0.10, 0.30, 0.15, 0.05, 0.30],  # from i
        [0.10, 0.00, 0.10, 0.15, 0.40, 0.10, 0.15],  # from ii
        [0.15, 0.10, 0.00, 0.30, 0.20, 0.05, 0.20],  # from III
        [0.40, 0.10, 0.10, 0.00, 0.15, 0.05, 0.20],  # from IV
        [0.35, 0.10, 0.10, 0.15, 0.00, 0.10, 0.20],  # from v
        [0.20, 0.15, 0.10, 0.20, 0.25, 0.00, 0.10],  # from vi°
        [0.45, 0.10, 0.10, 0.20, 0.10, 0.05, 0.00],  # from VII
    ],

    # Mode 3 — Phrygian: characteristic bII, cadence II→i
    3: [
        #  i     II    III   iv    v°    VI    vii
        [0.00, 0.25, 0.15, 0.20, 0.05, 0.20, 0.15],  # from i
        [0.50, 0.00, 0.10, 0.10, 0.05, 0.15, 0.10],  # from II
        [0.15, 0.15, 0.00, 0.25, 0.05, 0.25, 0.15],  # from III
        [0.20, 0.20, 0.15, 0.00, 0.05, 0.25, 0.15],  # from iv
        [0.25, 0.20, 0.15, 0.15, 0.00, 0.15, 0.10],  # from v°
        [0.15, 0.20, 0.15, 0.20, 0.05, 0.00, 0.25],  # from VI
        [0.25, 0.20, 0.15, 0.20, 0.05, 0.15, 0.00],  # from vii
    ],

    # Mode 4 — Lydian: characteristic II, bright sound
    4: [
        #  I     II    iii   iv°   V     vi    vii
        [0.00, 0.25, 0.10, 0.05, 0.30, 0.15, 0.15],  # from I
        [0.30, 0.00, 0.10, 0.05, 0.25, 0.15, 0.15],  # from II
        [0.15, 0.15, 0.00, 0.05, 0.25, 0.25, 0.15],  # from iii
        [0.30, 0.15, 0.15, 0.00, 0.20, 0.10, 0.10],  # from iv°
        [0.40, 0.15, 0.10, 0.05, 0.00, 0.20, 0.10],  # from V
        [0.15, 0.20, 0.15, 0.05, 0.25, 0.00, 0.20],  # from vi
        [0.30, 0.20, 0.15, 0.05, 0.15, 0.15, 0.00],  # from vii
    ],

    # Mode 5 — Mixolydian: characteristic bVII, I→VII→IV→I patterns
    5: [
        #  I     ii    iii°  IV    v     vi    VII
        [0.00, 0.10, 0.05, 0.30, 0.10, 0.10, 0.35],  # from I
        [0.15, 0.00, 0.05, 0.15, 0.30, 0.15, 0.20],  # from ii
        [0.20, 0.15, 0.00, 0.25, 0.15, 0.15, 0.10],  # from iii°
        [0.35, 0.10, 0.05, 0.00, 0.15, 0.10, 0.25],  # from IV
        [0.30, 0.10, 0.05, 0.20, 0.00, 0.15, 0.20],  # from v
        [0.15, 0.20, 0.05, 0.25, 0.20, 0.00, 0.15],  # from vi
        [0.45, 0.10, 0.05, 0.25, 0.10, 0.05, 0.00],  # from VII
    ],

    # Mode 6 — Aeolian: natural minor, VI→VII→i cadence
    6: [
        #  i     ii°   III   iv    v     VI    VII
        [0.00, 0.05, 0.15, 0.25, 0.15, 0.15, 0.25],  # from i
        [0.10, 0.00, 0.10, 0.10, 0.35, 0.20, 0.15],  # from ii°
        [0.10, 0.05, 0.00, 0.20, 0.15, 0.20, 0.30],  # from III
        [0.20, 0.05, 0.10, 0.00, 0.25, 0.20, 0.20],  # from iv
        [0.35, 0.05, 0.15, 0.15, 0.00, 0.20, 0.10],  # from v
        [0.10, 0.10, 0.15, 0.20, 0.15, 0.00, 0.30],  # from VI
        [0.45, 0.05, 0.15, 0.15, 0.10, 0.10, 0.00],  # from VII
    ],

    # Mode 7 — Locrian: unstable tonic, gravitates toward II and V
    7: [
        #  i°    II    iii   IV    V     VI    vii
        [0.00, 0.25, 0.15, 0.15, 0.20, 0.15, 0.10],  # from i°
        [0.10, 0.00, 0.15, 0.20, 0.25, 0.20, 0.10],  # from II
        [0.10, 0.20, 0.00, 0.20, 0.20, 0.20, 0.10],  # from iii
        [0.10, 0.15, 0.15, 0.00, 0.25, 0.25, 0.10],  # from IV
        [0.15, 0.20, 0.15, 0.15, 0.00, 0.20, 0.15],  # from V
        [0.10, 0.20, 0.15, 0.20, 0.20, 0.00, 0.15],  # from VI
        [0.15, 0.20, 0.15, 0.20, 0.20, 0.10, 0.00],  # from vii
    ],
}

# SATB voice ranges [lo, hi] in MIDI numbers
VOICE_RANGES = [
    (60, 79),  # Soprano: C4–G5
    (55, 72),  # Alto:    G3–C5
    (48, 67),  # Tenor:   C3–G4
    (40, 60),  # Bass:    E2–C4
]

# Key display names — prefer standard enharmonic spellings
KEY_DISPLAY = {
    0: 'C', 1: 'Db/C#', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F',
    6: 'F#/Gb', 7: 'G', 8: 'Ab', 9: 'A', 10: 'Bb', 11: 'B',
}
MAJOR_KEY_DISPLAY = {
    0: 'C', 1: 'Db', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F',
    6: 'F#', 7: 'G', 8: 'Ab', 9: 'A', 10: 'Bb', 11: 'B',
}
MINOR_KEY_DISPLAY = {
    0: 'C', 1: 'C#', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F',
    6: 'F#', 7: 'G', 8: 'G#', 9: 'A', 10: 'Bb', 11: 'B',
}

# music21 key strings (tonic name expected by music21.key.Key)
MAJOR_M21_KEY = {
    0: 'C', 1: 'D-', 2: 'D', 3: 'E-', 4: 'E', 5: 'F',
    6: 'F#', 7: 'G', 8: 'A-', 9: 'A', 10: 'B-', 11: 'B',
}
MINOR_M21_KEY = {
    0: 'c', 1: 'c#', 2: 'd', 3: 'e-', 4: 'e', 5: 'f',
    6: 'f#', 7: 'g', 8: 'g#', 9: 'a', 10: 'b-', 11: 'b',
}

NOTE_NAME_TO_PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


# ---------------------------------------------------------------------------
# Chord utilities
# ---------------------------------------------------------------------------

def notes_in_range(pc, lo, hi):
    """All MIDI note numbers with pitch class pc in [lo, hi]."""
    offset = (pc - lo % 12) % 12
    start = lo + offset
    return list(range(start, hi + 1, 12))


def get_chord_pcs(tonic_pc, offset, quality):
    """Frozenset of pitch classes for a chord."""
    root = (tonic_pc + offset) % 12
    return frozenset((root + i) % 12 for i in TRIAD_INTERVALS[quality])


# ---------------------------------------------------------------------------
# Progression generation
# ---------------------------------------------------------------------------

def generate_progression(n_bars, tonic_pc, chords_def, chord_names, transitions):
    """
    Return a list of n_bars chord dicts:
        {'pcs': frozenset, 'name': str, 'root_pc': int, 'chord_idx': int}
    """
    result = []
    idx      = 0     # start on I / i
    prev_idx = None  # chord before idx

    for _ in range(n_bars):
        offset, quality = chords_def[idx]
        root_pc = (tonic_pc + offset) % 12
        result.append({
            'pcs':       get_chord_pcs(tonic_pc, offset, quality),
            'name':      chord_names[idx],
            'root_pc':   root_pc,
            'chord_idx': idx,
        })
        row = list(transitions[idx])
        # Belt-and-suspenders: no same-chord repeat
        row[idx] = 0.0
        # Suppress immediate reversal (A→B→A) to prevent A→B→A→B bounce
        if prev_idx is not None:
            row[prev_idx] = 0.0
        prev_idx = idx
        idx = random.choices(range(len(row)), weights=row)[0]

    return result


# ---------------------------------------------------------------------------
# Voice leading
# ---------------------------------------------------------------------------

def has_parallel_perfect(prev, curr):
    """True if any voice pair has parallel perfect 5ths or octaves."""
    for i, j in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3)):
        pi, pj = prev[i], prev[j]
        ci, cj = curr[i], curr[j]
        # Oblique motion (one voice stationary) is always fine
        if pi == ci or pj == cj:
            continue
        prev_int = abs(pi - pj) % 12
        curr_int = abs(ci - cj) % 12
        if prev_int == curr_int and prev_int in (0, 7):
            return True
    return False


def score_voicing(voicing, prev, root_pc, tonic_pc, lt_pc, prev_chord_idx):
    """
    Lower score = preferred voicing.
    prev is None for the first chord.
    lt_pc: leading tone pitch class (tonic_pc + 11) % 12, or None
    prev_chord_idx: chord index of the previous chord (for LT resolution)
    """
    s, a, t, b = voicing
    score = 0.0

    if prev is None:
        # First chord: root in bass, balanced spacing, near mid-range
        if b % 12 != root_pc:
            score += 20.0
        score += max(0, s - a - 12) * 3.0
        score += max(0, a - t - 12) * 3.0
        for (lo, hi), v in zip(VOICE_RANGES, voicing):
            score += abs(v - (lo + hi) // 2) * 0.4
        return score

    # Smooth voice leading: penalise movement, extra for large leaps
    for pv, cv in zip(prev, voicing):
        mv = abs(pv - cv)
        score += mv * 2.0
        if mv > 4:
            score += mv * 2.5

    # Parallel perfect 5ths / octaves
    if has_parallel_perfect(prev, voicing):
        score += 120.0

    # Leading-tone resolution when moving to I/i from V or vii°/VII
    is_resolution = prev_chord_idx in (4, 6)
    if is_resolution and lt_pc is not None:
        for pv, cv in zip(prev, voicing):
            if pv % 12 == lt_pc:
                # Should step up by a semitone to the tonic
                if cv != pv + 1:
                    score += 40.0

    # Avoid doubling the leading tone
    if lt_pc is not None:
        if sum(1 for n in voicing if n % 12 == lt_pc) > 1:
            score += 50.0

    # Keep adjacent voices within an octave (S–A, A–T)
    score += max(0, s - a - 12) * 3.0
    score += max(0, a - t - 12) * 3.0

    # Discourage unisons between adjacent voices
    if s == a:
        score += 8.0
    if a == t:
        score += 8.0
    if t == b:
        score += 6.0

    return score


def voice_chord(chord, prev_voicing, tonic_pc, lt_pc, prev_chord_idx):
    """
    Find the best (S, A, T, B) MIDI note tuple for the given chord.
    Enumerates all valid voicings within SATB ranges and picks the
    lowest-scoring one.  Returns None if the search space is empty
    (should not happen in practice).
    """
    pcs     = chord['pcs']
    root_pc = chord['root_pc']

    # Candidate MIDI notes for each voice (all pitch classes of the chord in range)
    candidates = [
        sorted({n for pc in pcs for n in notes_in_range(pc, lo, hi)})
        for lo, hi in VOICE_RANGES
    ]

    best       = None
    best_score = float('inf')

    for s in candidates[0]:
        for a in candidates[1]:
            if a > s:
                continue  # Alto above Soprano
            for t in candidates[2]:
                if t > a:
                    continue  # Tenor above Alto
                for b in candidates[3]:
                    if b > t:
                        continue  # Bass above Tenor
                    voicing = (s, a, t, b)
                    # All three chord tones must be present
                    if not pcs.issubset({n % 12 for n in voicing}):
                        continue
                    sc = score_voicing(
                        voicing, prev_voicing, root_pc, tonic_pc, lt_pc, prev_chord_idx
                    )
                    if sc < best_score:
                        best_score = sc
                        best = voicing

    return best


# ---------------------------------------------------------------------------
# music21 score assembly
# ---------------------------------------------------------------------------

def build_score(voicings, m21_key, tempo_bpm):
    score = stream.Score()

    voice_names = ['Soprano', 'Alto', 'Tenor', 'Bass']
    clef_ctors  = [
        m21clef.TrebleClef,
        m21clef.TrebleClef,
        m21clef.Treble8vbClef,
        m21clef.BassClef,
    ]

    for vi, (vname, ClefCtor) in enumerate(zip(voice_names, clef_ctors)):
        part = stream.Part()
        part.id       = vname
        part.partName = vname

        for measure_num, voicing in enumerate(voicings, start=1):
            m = stream.Measure(number=measure_num)

            if measure_num == 1:
                m.append(ClefCtor())
                m.append(m21_key)
                m.append(meter.TimeSignature('4/4'))
                if vi == 0:
                    m.append(m21tempo.MetronomeMark(number=tempo_bpm))

            n = note.Note()
            n.pitch.midi    = voicing[vi]
            n.duration.type = 'whole'
            m.append(n)
            part.append(m)

        score.append(part)

    return score


def build_arpeggio_score(voicings, m21_key, tempo_bpm, pattern='ascending'):
    """Build a score with arpeggiated chords — one note per beat (quarter notes).

    Patterns:
        ascending  — Bass, Tenor, Alto, Soprano
        descending — Soprano, Alto, Tenor, Bass
        alternating — Bass, Soprano, Tenor, Alto (outside-in)
    """
    ORDER = {
        'ascending':   [3, 2, 1, 0],  # B T A S
        'descending':  [0, 1, 2, 3],  # S A T B
        'alternating': [3, 0, 2, 1],  # B S T A
    }
    order = ORDER.get(pattern, ORDER['ascending'])

    score = stream.Score()
    part = stream.Part()
    part.id       = 'Arpeggio'
    part.partName = 'Arpeggio'

    for measure_num, voicing in enumerate(voicings, start=1):
        m = stream.Measure(number=measure_num)

        if measure_num == 1:
            m.append(m21clef.TrebleClef())
            m.append(m21_key)
            m.append(meter.TimeSignature('4/4'))
            m.append(m21tempo.MetronomeMark(number=tempo_bpm))

        for idx in order:
            n = note.Note()
            n.pitch.midi    = voicing[idx]
            n.duration.type = 'quarter'
            m.append(n)

        part.append(m)

    score.append(part)
    return score


def build_single_track_score(voicings, m21_key, tempo_bpm):
    """Build a score with all four voices combined onto a single Part/track."""
    score = stream.Score()

    part = stream.Part()
    part.id       = 'Piano'
    part.partName = 'Piano'

    for measure_num, voicing in enumerate(voicings, start=1):
        m = stream.Measure(number=measure_num)

        if measure_num == 1:
            m.append(m21clef.TrebleClef())
            m.append(m21_key)
            m.append(meter.TimeSignature('4/4'))
            m.append(m21tempo.MetronomeMark(number=tempo_bpm))

        c = m21chord.Chord(list(voicing))
        c.duration.type = 'whole'
        m.append(c)
        part.append(m)

    score.append(part)
    return score


# ---------------------------------------------------------------------------
# Key parsing
# ---------------------------------------------------------------------------

def parse_key(key_str):
    """
    Parse a key string into (tonic_pc, mode).
    Uppercase first letter → major.  Lowercase → minor.
    Accidentals: '#' raises, 'b' lowers.
    Examples: 'C' → (0, major), 'd' → (2, minor), 'Bb' → (10, major),
              'f#' → (6, minor).
    Returns a random key/mode when key_str is empty.
    """
    if not key_str:
        return random.randint(0, 11), random.choice(['major', 'minor'])

    mode   = 'major' if key_str[0].isupper() else 'minor'
    letter = key_str[0].upper()

    if letter not in NOTE_NAME_TO_PC:
        print(f"Unrecognised note name '{letter}' — defaulting to C major.")
        return 0, 'major'

    tonic_pc = NOTE_NAME_TO_PC[letter]
    for ch in key_str[1:]:
        if ch == '#':
            tonic_pc = (tonic_pc + 1) % 12
        elif ch == 'b':
            tonic_pc = (tonic_pc - 1) % 12

    return tonic_pc, mode


def parse_key_for_mode(key_str):
    """
    Parse a key string into tonic_pc only (case-insensitive).
    Used when --mode is specified, so case does not imply major/minor.
    Returns a random tonic when key_str is empty.
    """
    if not key_str:
        return random.randint(0, 11)

    letter = key_str[0].upper()

    if letter not in NOTE_NAME_TO_PC:
        print(f"Unrecognised note name '{letter}' — defaulting to C.")
        return 0

    tonic_pc = NOTE_NAME_TO_PC[letter]
    for ch in key_str[1:]:
        if ch == '#':
            tonic_pc = (tonic_pc + 1) % 12
        elif ch == 'b':
            tonic_pc = (tonic_pc - 1) % 12

    return tonic_pc


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate a Bach-inspired four-part SATB harmony MIDI file.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--bars',   '-n', type=int,   default=8,
                        help='Number of measures (default: 8)')
    parser.add_argument('--key',    '-k', type=str,   default='',
                        help='Key: uppercase=major, lowercase=minor '
                             '(e.g. C, G, Bb, d, f#).  Random if omitted. '
                             'When --mode is used, case is ignored.')
    parser.add_argument('--mode',   '-m', type=int,   default=None,
                        choices=range(1, 8), metavar='1-7',
                        help='Mode: 1=Ionian 2=Dorian 3=Phrygian '
                             '4=Lydian 5=Mixolydian 6=Aeolian 7=Locrian')
    parser.add_argument('--tempo',  '-t', type=int,   default=80,
                        help='Tempo in BPM (default: 80)')
    parser.add_argument('--arpeggio', '-a', type=str, nargs='?',
                        const='ascending', default=None,
                        choices=['ascending', 'descending', 'alternating'],
                        metavar='PATTERN',
                        help='Also output an arpeggiated MIDI file. '
                             'Patterns: ascending (default), descending, alternating')
    parser.add_argument('--output', '-o', type=str,   default='harmony.mid',
                        help='Output MIDI filename (default: harmony.mid)')
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Select chord vocabulary, transitions, and key info
    # ------------------------------------------------------------------
    if args.mode is not None:
        tonic_pc    = parse_key_for_mode(args.key)
        chords_def  = MODE_CHORDS[args.mode]
        chord_names = MODE_NAMES[args.mode]
        transitions = MODE_TRANSITIONS[args.mode]
        has_lt      = MODE_HAS_LEADING_TONE[args.mode]

        mode_label  = MODE_DISPLAY_NAMES[args.mode]
        key_disp    = KEY_DISPLAY[tonic_pc]
        m21_tonic   = MAJOR_M21_KEY[tonic_pc]
        m21_mode_s  = MODE_M21_STRINGS[args.mode]
        the_key     = m21key.Key(m21_tonic, m21_mode_s)

        print(f"Key: {key_disp} {mode_label}  |  Bars: {args.bars}  |  Tempo: {args.tempo} BPM")
    else:
        tonic_pc, mode = parse_key(args.key)

        if mode == 'major':
            chords_def  = MAJOR_CHORDS
            chord_names = MAJOR_NAMES
            transitions = MAJOR_TRANSITIONS
            has_lt      = True
            key_disp    = MAJOR_KEY_DISPLAY[tonic_pc]
            key_str     = MAJOR_M21_KEY[tonic_pc]
            the_key     = m21key.Key(key_str)
        else:
            chords_def  = MINOR_CHORDS
            chord_names = MINOR_NAMES
            transitions = MINOR_TRANSITIONS
            has_lt      = True  # harmonic minor has raised leading tone
            key_disp    = MINOR_KEY_DISPLAY[tonic_pc]
            key_str     = MINOR_M21_KEY[tonic_pc]
            the_key     = m21key.Key(key_str)

        mode_label = 'major' if mode == 'major' else 'minor'
        print(f"Key: {key_disp} {mode_label}  |  Bars: {args.bars}  |  Tempo: {args.tempo} BPM")

    lt_pc = (tonic_pc + 11) % 12 if has_lt else None

    # ------------------------------------------------------------------
    # Generate progression and voice it
    # ------------------------------------------------------------------
    progression = generate_progression(args.bars, tonic_pc, chords_def,
                                       chord_names, transitions)
    print(f"Chords: {' - '.join(c['name'] for c in progression)}")

    voicings   = []
    prev       = None
    prev_idx   = None
    for chord in progression:
        v = voice_chord(chord, prev, tonic_pc, lt_pc, prev_idx)
        if v is None:
            print(f"  Warning: no valid voicing found for {chord['name']}, repeating previous.")
            v = prev if prev is not None else (67, 64, 60, 48)
        voicings.append(v)
        prev     = v
        prev_idx = chord['chord_idx']

    # Print voicings for quick inspection
    names = ['S', 'A', 'T', 'B']
    for i, (chord, v) in enumerate(zip(progression, voicings), start=1):
        pitches = ' '.join(f'{nm}:{note.Note(midi=p).nameWithOctave}' for nm, p in zip(names, v))
        print(f"  Bar {i:2d}  {chord['name']:5s}  {pitches}")

    # Derive single-track filename: "harmony.mid" → "harmony_single.mid"
    base, ext = args.output.rsplit('.', 1) if '.' in args.output else (args.output, 'mid')
    single_output = f"{base}_single.{ext}"

    score = build_score(voicings, the_key, args.tempo)
    score.write('midi', fp=args.output)
    print(f"\nSaved → {args.output}  (4 tracks)")

    single = build_single_track_score(voicings, the_key, args.tempo)
    single.write('midi', fp=single_output)
    print(f"Saved → {single_output}  (1 track)")

    if args.arpeggio:
        arp_output = f"{base}_arpeggio.{ext}"
        arp_score = build_arpeggio_score(voicings, the_key, args.tempo, args.arpeggio)
        arp_score.write('midi', fp=arp_output)
        print(f"Saved → {arp_output}  (arpeggio, {args.arpeggio})")


if __name__ == '__main__':
    main()
