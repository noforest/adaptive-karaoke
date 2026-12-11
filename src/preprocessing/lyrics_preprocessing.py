"""
Paroles DALI -> phonèmes, mot par mot avec les timestamps de DALI.
Utilisé par phonemize_songs.py, qui appelle phonemize_song(id) pour chaque chanson.

Pipeline de phonemize_song(id) :
- lire l'annotation DALI : la langue, les lignes, les mots avec leurs temps
- group_by_line : ranger chaque mot dans sa ligne
- clean : minuscules, sans ponctuation, les mots vides sont retirés
- espeak phonémise chaque LIGNE entière, toutes les lignes en un seul appel.
- split_phrase : découpe sur "|" pour rendre à chaque mot DALI ses phonèmes, donc son
  timestamp. 

  Si espeak ne rend pas autant de mots que DALI ("1984" devient
  "mille neuf cent..."), on ne sait plus quel bloc va à quel mot : cette ligne seule
  est refaite mot par mot (phonemize_word_by_word, sans liaison)

- résultat : {"lang", "words": [{start, end, text, phones}], "n_lines", "n_fallback"}

Les phonèmes restent en texte ici. Leur conversion en ids (PHONE2ID de const.py) se fait
à l'étape des clips.
"""
import re

from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

from dali.dali_reader import read_annotation

# Anglais en en-us (pas en-gb) car l'inventaire de jhuang448 est américain (ɚ, oʊ, ɑːɹ).
LANG_TRANSLATION = {'french':'fr-fr',  'spanish': 'es', 'italian': 'it',
                    'english': 'en-us', 'german': 'de', 'swedish': 'sv', 
                    # 'polish': 'pl', 'dutch': 'nl',
                    # 'turkish': 'tr', 'norwegian': 'nb', 'hungarian': 'hu',
                    # 'czech': 'cs', 'welsh': 'cy', 'estonian': 'et',
                    # 'swahili': 'sw', 'finnish': 'fi', 'portuguese': 'pt',
                    # 'croatian' : 'hr', 'latin': 'la', 'hawaiian': 'haw'
}


# Dans la sortie d'espeak : ";" entre deux phonèmes, "|" entre deux mots
SEPARATOR = Separator(phone=";", word="|", syllable="")

_backends = {}


def _backend(lang):
    """Un backend espeak par langue, créé une seule fois (le créer coûte cher)."""
    if lang not in _backends:
        _backends[lang] = EspeakBackend(lang, language_switch="remove-flags")
    return _backends[lang]


def clean(text):
    """Minuscules, sans la ponctuation retirée par jhuang448 ni nos séparateurs ";" et "|",
    espaces multiples réduits à un seul. Ex. " Là, (oui)! " -> "là oui"."""
    text = text.lower()
    text = re.sub(r'[;:,.!"?()\-|]', "", text)
    return " ".join(text.split())


def group_by_line(words, lines):
    """Mots de chaque ligne. Dans DALI, l'index d'un mot est le numéro de sa ligne"""
    groups = [[] for _ in lines]
    for word in words:
        groups[word["index"]].append(word)
    return groups


def split_phrase(output, n_words):
    """'l;e;z|a;m;i' -> [['l', 'e', 'z'], ['a', 'm', 'i']], ou None si espeak n'a pas rendu n_words mots."""
    words = [[p for p in word.split(";") if p.strip()] for word in output.split("|")]
    return words if len(words) == n_words else None


def phonemize_word_by_word(backend, line):
    """
    Repli pour une ligne : un appel espeak par mot, donc toujours un résultat par mot.
    Si espeak coupe un mot en plusieurs ("1984"), tous les phonèmes restent à ce mot.
    """
    outputs = backend.phonemize([word["clean"] for word in line], separator=SEPARATOR, strip=True)
    return [[p for p in output.replace("|", ";").split(";") if p.strip()] for output in outputs]


def phonemize_song(song_id):
    """
    Renvoie {"lang", "words": [{start, end, text, phones}], "n_lines", "n_fallback"},
    ou None si la langue n'est pas dans LANG_TRANSLATION.
    
    ici, 
    - `lines` est une liste de lignes et chaque ligne est une liste de mots
    - `outputs` contient la réponse d'espeak: une les phonèmes des mots par ligne

    Exemples:
        lines = [
          [ {"start": 0.0, "end": 0.3, "text": "Les",  "clean": "les"},
            {"start": 0.3, "end": 0.8, "text": "amis", "clean": "amis"} ],
          [ {"start": 2.0, "end": 2.3, "text": "C'est", "clean": "c'est"},
            {"start": 2.3, "end": 2.5, "text": "en",    "clean": "en"},
            {"start": 2.5, "end": 3.5, "text": "1984",  "clean": "1984"} ],
        ]

        outputs = [ "l;e;z|a;m;i",
                    "s;ɛ|ɑ̃|m;i;l|n;œ;f|s;ɑ̃|k;a;t;ʁ;ə|v;ɛ̃|k;a;t;ʁ" ]
    """
    annot = read_annotation(song_id)
    lang = LANG_TRANSLATION.get(annot["info"]["metadata"]["language"])
    if lang is None:
        return None
    lyrics = annot["annotations"]["annot"]
    backend = _backend(lang)

    lines = []
    for line_words in group_by_line(lyrics["words"], lyrics["lines"]):
        line = []
        for word in line_words:
            cleaned = clean(word["text"])
            if cleaned != "":
                line.append({"start": word["time"][0], "end": word["time"][1],
                             "text": word["text"], "clean": cleaned})
        if line:
            lines.append(line)

    phrases = [" ".join(word["clean"] for word in line) for line in lines]
    outputs = backend.phonemize(phrases, separator=SEPARATOR, strip=True)

    words = []
    n_fallback = 0
    for line, output in zip(lines, outputs):
        phones_per_word = split_phrase(output, len(line))
        if phones_per_word is None:
            n_fallback += 1
            phones_per_word = phonemize_word_by_word(backend, line)

        for word, phones in zip(line, phones_per_word):
            if phones:
                words.append({"start": word["start"], "end": word["end"],
                              "text": word["text"], "phones": phones})

    return {"lang": lang, "words": words, "n_lines": len(lines), "n_fallback": n_fallback}
