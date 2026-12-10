import json
from phonemizer import phonemize
from phonemizer.separator import Separator

import dataclasses
from pathlib import Path
import datetime

from dali.dali_reader import read_annotation
from const import ANNOTATIONS, LOGS_DIR

ANNOTATIONS.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

LANG_TRANSLATION = {'dutch': 'nl', 'spanish': 'es', 'italian': 'it', 'french': 'fr-fr', 'english': 'en-gb', 'german': 'de', 'swedish': 'sv', 'polish': 'pl',
    # 'turkish': 'tr', 'norwegian': 'nb', 'hungarian': 'hu', 'czech': 'cs', 'welsh': 'cy', 'estonian': 'et', 'swahili': 'sw', 'finnish': 'fi', 'portuguese': 'pt', 'croatian' : 'hr', 'latin': 'la', 'hawaiian': 'hav'
}


separator = Separator(phone="", syllable=None, word=" | ")

@dataclasses.dataclass
class Word:
    start: float
    end: float
    text: str
    lang: str
    phonem: str | None=None

def read_text_from_timestamp(song_id, start_time, length=30):
    annot = read_annotation(song_id=song_id)
    lang = annot["info"]["metadata"]["language"]
    if lang not in LANG_TRANSLATION:
        print('Lang not supported for phonemizer')
        return

    word_data = annot["annotations"]["annot"]["words"]

    crop_start = start_time
    crop_end = start_time + length

    selected = [
        item for item in word_data
        if item["time"][0] >= crop_start
        and item["time"][1] <= crop_end
    ]
    words = []
    for item in selected:
        word = Word(
            item["time"][0],
            item["time"][1],
            item["text"],
            LANG_TRANSLATION[lang],
            phonemize(
                item['text'],
                language=LANG_TRANSLATION[lang],
                backend="espeak",
                strip=True,
            )
        )
        words.append(word)
    return words


def save_words(words: list[Word], id: str, w:bool) -> None:
    filename = id + '.json' if not w else id + '_w.json'
    filename = ANNOTATIONS / filename
    data = [dataclasses.asdict(word) for word in words]
    Path(filename).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def load_words(id: str) -> list[Word]:
    filename = id + '.json'
    filename = Path(ANNOTATIONS / filename)
    data = json.loads(Path(filename).read_text(encoding="utf-8"))
    return [Word(**item) for item in data]


def phenomize_song(id, w=False):
    """If words set to true, we apply word wise phonemisation.
    This is useful, the word length of the phonemes list (separated by spaces) is not the same lenght as the list of words
    """
    annot = read_annotation(id)
    lang = annot["info"]["metadata"]["language"]
    if lang not in LANG_TRANSLATION:
        # print('Lang not supported for phonemizer')
        return -2
    song_lines = annot['annotations']['annot']['lines']

    phonemes = []
    for l in song_lines:
        phonem = phonemize(l['text'].replace(" ", " | "), language=LANG_TRANSLATION[lang], backend="espeak",  strip=True)
        phonemes.append(phonem)

    phonemes = " ".join(phonemes).split(" ")
    word_data = annot["annotations"]["annot"]["words"]

    if w:
        phonemes = [phonemize(w['text'], language=LANG_TRANSLATION[lang], backend="espeak", strip=True) for w in word_data]
    if len(phonemes) != len(word_data):
        log_file = LOGS_DIR / f'phonemize_{datetime.datetime.now().strftime("%Y-%m-%d-%H%M")}.txt'
        open(log_file, 'a').writelines(id + '\n')
        return -1
    words = []
    for idx, item in enumerate(word_data, start=0):
        word = Word(
            item["time"][0],
            item["time"][1],
            item["text"],
            LANG_TRANSLATION[lang],
            phonemes[idx]
        )
        words.append(word)
    for i, word in enumerate(words):
        try:
            dataclasses.asdict(word)
        except TypeError as exc:
            print("Failed at index:", i, "value:", repr(word), "error:", exc)
            raise
    save_words(words, id, w)
    return 1
