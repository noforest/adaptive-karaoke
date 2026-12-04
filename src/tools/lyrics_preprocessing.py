from bisect import bisect_left
from phonemizer import phonemize

from dataclasses import dataclass
from dali_reader import read_annotation

LANG_TRANSLATION = {'dutch': 'nl'}


@dataclass
class Word:
    start: float
    end: float
    text: str
    phonem: str | None=None

    def generate_phonemes(self) -> None:
        self.phonemes = phonemize(
            self.text,
            language=self.language,
            backend="espeak",
            strip=True,
            preserve_punctuation=False,
        )

# TODO
# Watch out not to crop the word
def read_text_from_timestamp(song_id, start_time=0, length=30):
    annot = read_annotation(song_id=song_id)
    lang = annot["info"]["metadata"]["language"]
    return lang

#     word_data = annot["annotations"]["annot"]["words"]
#
#     crop_start = start_time
#     crop_end = start_time + length
#
#     selected = [
#         item for item in word_data
#         if item["time"][0] >= crop_start
#         and item["time"][1] <= crop_end
#     ]
#     words = []
#     for item in selected:
#         word = Word(
#             item["time"][0],
#             item["time"][1],
#             item["text"],
#             LANG_TRANSLATION[lang],
#         )
#         word.phonemes = phonemize(
#             word.text,
#             language=LANG_TRANSLATION[lang],
#             backend="espeak",
#             strip=True,
#         )
#         words.append(word)
#     return words
