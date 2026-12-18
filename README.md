## Notes

### Techniques
- **From scratch** : modèle entraîné sur DALI sans professeur
- **Distillation** : modèle entraîné à imiter le modèle pré-entraîné du repo suivant [https://github.com/jhuang448/LyricsAlignment-Multilingual/](https://github.com/jhuang448/LyricsAlignment-Multilingual/)

### Ordre recommandé
1. Entraîner from scratch, puis brancher le DTW
2. Comparer au modèle pré-entraîné
3. Distillation seulement si écart est important

### Liens
- [https://github.com/jhuang448/LyricsAlignment-Multilingual/](https://github.com/jhuang448/LyricsAlignment-Multilingual/)
- [https://github.com/charlesbrazier/opera_tracker/blob/master/fast_dtw.pyx](https://github.com/charlesbrazier/opera_tracker/blob/master/fast_dtw.pyx)

### Code
Les scripts se lancent depuis la racine du repo : `python src/<dossier>/<script>.py`.
```
src/
├── const.py           chemins des données + paramètres des papiers
├── dali/              récupérer DALI : lecture des annotations, téléchargement, toy dataset
├── preprocessing/     offline, dans l'ordre : spectros, phonèmes, clips
└── models/            crnn.py (causal), cp_resnet.py
```

### Données
- deepeirb : vraies données dans `/data1/nforest001/karaoke-project/data`
  (`KARAOKE_TOY=1 python src/...` pour utiliser le toy dataset à la place)
- ailleurs (sas) : toujours le toy dataset `<repo>/toydata`
- rien n'est créé automatiquement

Toy dataset : `src/dali/generate_toy_dataset.py` sur deepeirb, puis rsync de `<repo>/toydata/` vers
`<repo>/toydata/` sur sas.

### Dépendances

pip install -U "yt-dlp[default]"

## TODO
- [x] rendre les fichiers et params robustes
- [x] mettre les parametres selon les papier (sample rate, hop distance, num mels)
- [x] toy dataset
- [x] téléchargement audio DALI (`src/dali/dali_worker.py`)
- [ ] clean up le code
- [x] LYRICS:
  - [x] obtenir les texts des chansion avec timesteps (`phones/<id>.json`)
  - [x] convertir le mot en phonem (espeak, 6 langues de `LANG_TRANSLATION`)
  - [x] traduire les phonem en bon alphabet -> voir "Preprocessing offline", étape 2
- [ ] clip ou pas de mots -> classe instumental a voir comment les autres ont fait
- [ ] MODEL
  - [ ] preparation des paroles en clip de 30s (ignorere les mots chevauchant) -> étape 3
  - [x] splits (train / valid / test) -> étape 4
  - [x] construire model architecture selon les papiers avec des parametres robustes. (brouillon causal dans `src/models/crnn.py`)
  - [ ] premier test shapes etc pour les models et architectures
  - [ ] ajouter des données de test éventuellement (en telechant les sous-titre youtube ou api spotify ou un mec ou claude)

### Preprocessing offline (à finir AVANT l'entraînement)
Consigne du prof : rien à la volée dans le DataLoader. Tout est calculé et écrit
sur disque une fois. Le DataLoader ne fait que `np.load` + `torch.from_numpy`.
Pas de séparation de la voix : on entraîne sur le mix (consigne du prof),
`audio_splitter.py` a été supprimé.

1. **Spectrogrammes** (`src/preprocessing/audio_preprocessing.py`)
   - [x] un dossier par jeu de paramètres (`spectro/brazier/`, `spectro/park/`, sinon
     `spectro/sr16000_fft320_hop160_mel80/` pour des params à la main), changer
     de params écrit ailleurs au lieu de réutiliser d'anciens fichiers
   - [x] corriger la docstring (`n_fft=320`, pas 512)
   - [x] lancer sur toutes les chansons de `songs/` (le mix) sur deepeirb :
     `python src/preprocessing/audio_preprocessing.py` (reprend où il s'est arrêté si on le relance)
   - [x] toy dataset sur sas : `KARAOKE_TOY=1 python src/preprocessing/audio_preprocessing.py`
2. **Phonèmes** (`src/preprocessing/lyrics_preprocessing.py`, lancé par `phonemize_songs.py`)
   - [x] phonémiser par **ligne** et pas par mot (consigne du prof : garder les liaisons,
     "les amis" -> `l e z | a m i`), en gardant le timestamp de chaque mot grâce au
     séparateur de mots `|`. Si espeak ne rend pas le même nombre de mots ("1984"), seule
     cette ligne est refaite mot par mot
   - [x] phonèmes séparés (`;`), plus de "θɹuː" collé
   - [x] anglais en `en-us` (pas `en-gb`, l'inventaire de jhuang448 est américain), minuscules,
     sans ponctuation, marqueurs de langue `(en)` retirés
   - [x] 6 langues phonémisées : en, fr, de, it, es (celles de jhuang448) + sv, la seule
     liste des langues est `LANG_TRANSLATION` (toy dataset, phonèmes et clips s'y alignent)
   - [x] inventaire de jhuang448 dans `src/const.py` (`PHONES`, `PHONE2ID`) : 69 phonèmes +
     espace (69) + inconnu (70) + blank (71) = 72 classes, requis pour la distillation
   - [x] un seul fichier par chanson : `phones/<id>.json` (fini `annot/<id>.json` et `_w.json`)
   - [x] lancer sur le toy dataset (sas) : `python src/preprocessing/phonemize_songs.py`, puis
     regarder le tableau final (% de lignes en repli, % d'inconnus, top inconnus par langue)
   - [x] pas de correspondance vers l'inventaire : les phonèmes hors inventaire restent
     la classe inconnu (70), comme chez jhuang448
   - [x] lancer sur tout DALI (deepeirb), vérifier qu'espeak-ng est installé (`espeak-ng --version`)
   - [x] supprimer l'ancien dossier `annot/` (plus lu)
   - [x] bilan sur tout DALI (6168 chansons) : en, de, es, fr, it entre 0,7 et 2 % d'inconnus,
     sv 3,6 %, mais nl 14,7 % et pl 11,1 % (+ 28,7 % de lignes en repli pour pl).
     Décision : **nl et pl écartés** (137 chansons, ~2 % des données) : retirés de
     `LANG_TRANSLATION`. Pourquoi : on se limite aux 70 symboles de jhuang448 (69 phonèmes
     + espace, comme sur leur GitHub, pour la distillation), et nl et pl en sortent trop souvent
     (11 à 15 % d'inconnus), pour seulement ~2 % des données
   - [ ] supprimer les 137 json nl et pl de `phones/` sur deepeirb, pour que le disque
     corresponde au code
3. **Clips de 30 s** (`src/preprocessing/make_clips.py`, découpage dans `audio_slices.py`)
   - [x] `make_clips.py` (mêmes presets que l'étape 1) : `spectro/<preset>/` + `phones/` ->
     `clips/<preset>/<id>_<k>.npz` (spectro float16, ids, `t0`) + `index.csv` pour l'étape 4
     - clips complets de 30 s toutes les 10 s, plus un dernier calé sur la fin, pas de padding
     - cible : phonèmes des mots entièrement dans le clip, `␣` entre les mots, inconnu = 70.
       Ex. : « les amis » dedans et « bonjour » coupé à la fin donnent `l e z ␣ a m i`, le début
       de « bonjour » reste audible (la CTC le met en blank) et il sera entier dans le clip suivant
     - aucun mot dans le clip : cible `[72]` (instrumental, consigne du prof). Que des mots
       coupés par les bords : clip jeté (on y chante, ce n'est pas instrumental)
     - jetés aussi : les clips qui ne respectent pas la contrainte CTC
       (frames >= nb phonèmes + répétitions)
     - disque : ~11 Mo / chanson de 4 min, ~60 Go pour brazier sur tout DALI
   - [ ] ajouter les lyrics à l'interieur des clips 
   - [ ] lancer sur le toy dataset (sas) puis sur tout DALI (deepeirb), regarder le bilan final
     (clips, instrumentaux, jetés). Relancer reprend où il s'est arrêté
   - [ ] question au prof : dans un clip avec paroles, un long passage instrumental entre
     deux phrases reste en blank. Faut-il y insérer le token instrumental dans la cible ?
4. **Filtrage + splits**
   - [x] garder seulement les chansons ayant wav + spectro + json dans une langue de
     `LANG_TRANSLATION` : déjà fait par `make_clips.py`, `index.csv` ne contient qu'elles
   - [ ] filtrer les annotations mal alignées avec `annot["info"]["scores"]["NCC"]` (seuil à fixer)
   - [ ] récupérer le découpage train/valid de jhuang448 (test = Jamendo / MUSDB, pas DALI)
   - [ ] split **par chanson**, jamais par clip (les clips se chevauchent de 20 s)
   - [ ] normalisation : moyenne/écart-type des spectros sur le train seulement, sauvés
     dans `stats.npz` pour standardiser (en plus du `ref=np.max` par chanson)
   - [ ] compter la part de clips instrumentaux (intros, solos, fins) et en retirer une
     partie du train s'ils déséquilibrent trop les données
   - [ ] écrire un manifest (`train.csv`, `valid.csv` : chemin clip, nb phonèmes, langue,
     instrumental)
5. **Avant de lancer**
   - [ ] `crnn.py` : passer de `CrossEntropyLoss` à `CTCLoss(blank=BLANK_ID, zero_infinity=True)`,
     sortie sur `N_CLASSES` = 73 classes (le code d'exemple a encore `n_phones = 72` en dur),
     sortir le code d'exemple du module
   - [ ] distillation (plus tard) : le modèle de jhuang448 n'a pas de classe instrumental,
     comparer seulement les 72 classes communes
   - [ ] Dataset minimal sur le manifest + test des shapes sur le toy dataset
   - [ ] overfit sur ~10 clips (la loss doit tendre vers 0) avant de lancer sur tout DALI

### Pipeline de sortie
- [ ] recuperer le flux audio
- [ ] calculer les features selon les parametres du model sur le flux audio
- [ ] envoyer la fenetre au model entrainer
- [ ] voir comment faire un aligmenent avec le texte annoter
- [ ] 


## DALI

Phonemiser de DALI utiliser ce [github](https://github.com/cmusphinx/g2p-seq2seq)
