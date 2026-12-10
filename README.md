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

### Données
`src/tools/const.py` prend le premier dossier qui existe : `$KARAOKE_DATA`,
`/data1/nforest001/karaoke-data` (deepeirb), sinon `<repo>/data` (sas). Rien n'est créé
automatiquement : un pc sans données reste sans données.
Toy dataset : `generate_toy_dataset.py` sur deepeirb (écrit `<repo>/toydata/`), puis copier
ce dossier dans `<repo>/data/` sur sas.

### Dépendances

pip install -U "yt-dlp[default]"

## TODO
- [x] rendre les fichiers et params robustes
- [x] mettre les parametres selon les papier (sample rate, hop distance, num mels)
- [x] toy dataset
- [x] téléchargement audio DALI (`dali_worker.py`)
- [ ] clean up le code
- [ ] LYRICS:
  - [x] obtenir les texts des chansion avec timesteps (`annot/<id>.json` ou `<id>_w.json`)
  - [x] convertir le mot en phonem (espeak, 8 langues de `LANG_TRANSLATION`)
  - [ ] traduire les phonem en bon alphabet -> voir "Preprocessing offline", étape 2
- [ ] clip ou pas de mots -> classe instumental a voir comment les autres ont fait
- [ ] MODEL
  - [ ] preparation des paroles en clip de 30s (ignorere les mots chevauchant) -> étape 3
  - [ ] splits (train / valid / test) -> étape 4
  - [ ] construire model architecture selon les papiers avec des parametres robustes. (brouillon causal dans `crnn.py`)
  - [ ] premier test shapes etc pour les models et architectures
  - [ ] ajouter des données de test éventuellement (en telechant les sous-titre youtube ou api spotify ou un mec ou claude)

### Preprocessing offline (à finir AVANT l'entraînement)
Consigne du prof : rien à la volée dans le DataLoader. Tout est calculé et écrit
sur disque une fois. Le DataLoader ne fait que `np.load` + `torch.from_numpy`.
Pas de séparation de la voix : on entraîne sur le mix (consigne du prof),
`audio_splitter.py` n'est pas utilisé.

1. **Spectrogrammes** (`audio_preprocessing.py`)
   - [ ] lancer sur toutes les chansons de `songs/` (le mix)
   - [ ] un dossier par jeu de paramètres (`spectro/brazier/`, `spectro/park/`) : les noms
     de fichiers ne contiennent pas les params, donc changer de params ne recalcule rien
   - [ ] corriger la docstring (`n_fft=512` écrit, mais `BRAZIER_2021` met 320)
   - [ ] normalisation : `ref=np.max` par chanson -> calculer moyenne/écart-type
     sur le train et les sauver (`stats.npz`) pour standardiser
2. **Alphabet de phonèmes -> ids**
   - [ ] phonèmes aujourd'hui collés (`Separator(phone="")`) : "θɹuː" n'est pas découpable
     sans ambiguïté (aɪ, uː...). Re-phonémiser avec `phone=" "`
   - [ ] nettoyer la sortie espeak : accents `ˈ ˌ`, marqueurs de langue `(en)`, longueur...
   - [ ] fixer l'inventaire : reprendre celui de jhuang448 (69 phonèmes + `␣` + inconnu +
     blank = 72 classes), sinon la distillation (KL) sera impossible (mêmes classes requises)
   - [ ] sauver le mapping `phone2id.json`, phonème hors inventaire -> inconnu (70)
   - [ ] choisir `<id>.json` sinon `<id>_w.json` quand les deux existent
3. **Clips de 30 s** (`audio_slices.py` contient la logique, mais à la volée)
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
   - [ ] écrire un manifest (`train.csv`, `valid.csv` : chemin clip, nb phonèmes, langue)
5. **Avant de lancer**
   - [ ] `crnn.py` : passer de `CrossEntropyLoss` à `CTCLoss(blank=71, zero_infinity=True)`,
     sortir le code d'exemple du module
   - [ ] `cp_resnet.py` : modèle de classification copié d'un template, sans rapport avec
     la tâche -> supprimer
   - [ ] Dataset minimal sur le manifest + test des shapes sur le toy dataset
   - [ ] overfit sur ~10 clips (la loss doit tendre vers 0) avant de lancer sur tout DALI



## DALI

Phonemiser de DALI utiliser ce [github](https://github.com/cmusphinx/g2p-seq2seq)
