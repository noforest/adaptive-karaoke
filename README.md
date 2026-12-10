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
- [ ] LYRICS:
  - [x] obtenir les texts des chansion avec timesteps (`annot/<id>.json` ou `<id>_w.json`)
  - [x] convertir le mot en phonem (espeak, 8 langues de `LANG_TRANSLATION`)
  - [ ] traduire les phonem en bon alphabet -> voir "Preprocessing offline", étape 2
- [ ] clip ou pas de mots -> classe instumental a voir comment les autres ont fait
- [ ] MODEL
  - [ ] preparation des paroles en clip de 30s (ignorere les mots chevauchant) -> étape 3
  - [ ] splits (train / valid / test) -> étape 4
  - [ ] construire model architecture selon les papiers avec des parametres robustes. (brouillon causal dans `src/models/crnn.py`)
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
   - [ ] lancer sur toutes les chansons de `songs/` (le mix) sur deepeirb :
     `python src/preprocessing/audio_preprocessing.py` (reprend où il s'est arrêté si on le relance)
   - [x] toy dataset sur sas : `KARAOKE_TOY=1 python src/preprocessing/audio_preprocessing.py`
2. **Alphabet de phonèmes -> ids**
   - [ ] phonèmes aujourd'hui collés (`Separator(phone="")`) : "θɹuː" n'est pas découpable
     sans ambiguïté (aɪ, uː...). Re-phonémiser avec `phone=" "`
   - [ ] nettoyer la sortie espeak : accents `ˈ ˌ`, marqueurs de langue `(en)`, longueur...
   - [ ] fixer l'inventaire : reprendre celui de jhuang448 (69 phonèmes + `␣` + inconnu +
     blank = 72 classes), sinon la distillation (KL) sera impossible (mêmes classes requises)
   - [ ] sauver le mapping `phone2id.json`, phonème hors inventaire -> inconnu (70)
   - [ ] choisir `<id>.json` sinon `<id>_w.json` quand les deux existent
3. **Clips de 30 s** (`src/preprocessing/audio_slices.py` contient la logique, mais à la volée)
   - [ ] script qui écrit pour chaque clip : spectro `[80, 3000]` (float16), suite d'ids
     de phonèmes (mots entièrement dans la fenêtre, `␣` entre les mots), `n_valid`, `t0`
   - [ ] estimer le disque avant : ~11 Mo / chanson de 4 min (pas de 10 s, float16)
   - [ ] vérifier la contrainte CTC : frames >= nb phonèmes + répétitions, sinon jeter le clip
   - [ ] clips sans paroles : les jeter pour le 1er entraînement (une cible CTC vide est
     possible, à rediscuter avec le prof)
4. **Filtrage + splits**
   - [ ] garder seulement les chansons ayant : wav + spectro + json + langue supportée
   - [ ] filtrer les annotations mal alignées avec `annot["info"]["scores"]["NCC"]` (seuil à fixer)
   - [ ] récupérer le découpage train/valid de jhuang448 (test = Jamendo / MUSDB, pas DALI)
   - [ ] split **par chanson**, jamais par clip (les clips se chevauchent de 20 s)
   - [ ] normalisation : moyenne/écart-type des spectros sur le train seulement, sauvés
     dans `stats.npz` pour standardiser (en plus du `ref=np.max` par chanson)
   - [ ] écrire un manifest (`train.csv`, `valid.csv` : chemin clip, nb phonèmes, langue)
5. **Avant de lancer**
   - [ ] `crnn.py` : passer de `CrossEntropyLoss` à `CTCLoss(blank=71, zero_infinity=True)`,
     sortir le code d'exemple du module
   - [ ] Dataset minimal sur le manifest + test des shapes sur le toy dataset
   - [ ] overfit sur ~10 clips (la loss doit tendre vers 0) avant de lancer sur tout DALI



## DALI

Phonemiser de DALI utiliser ce [github](https://github.com/cmusphinx/g2p-seq2seq)
