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

### Dépendances

pip install -U "yt-dlp[default]"

## TODO
- [x] rendre les fichiers et params robustes
- [x] mettre les parametres selon les papier (sample rate, hop distance, num mels)
- [x] toy dataset
- [ ] clean up le code
- [ ] LYRICS:
  - [ ] obtenir les texts des chansion avec timesteps 
  - [ ] convertir le mot en phonem ou traduire les phonem en bon alphabet 
- [ ] clip ou pas de mots -> classe instumental a voir comment les autres ont fait
- [ ] MODEL
  - [ ] preparation des paroles en clip de 30s (ignorere les mots chevauchant)
  - [ ] splits (train / valid / test)
  - [ ] construire model architecture selon les papiers avec des parametres robustes.
  - [ ] premier test shapes etc pour les models et architectures
  - [ ] ajouter des données de test éventuellement (en telechant les sous-titre youtube ou api spotify ou un mec ou claude)



## DALI

Phonemiser de DALI utiliser ce [github](https://github.com/cmusphinx/g2p-seq2seq)
