# More-data CV comparison (speaker-grouped, 5 folds; RAVDESS 01-20 + CREMA-D dev speakers)

## 6-class: neutral, happy, sad, angry, fearful, disgust

| Training | Corpus | n | Accuracy | Macro-F1 (classes present) |
|---|---|---|---|---|
| RAVDESS-only (C=0.1) | overall | 7334 | 36.2% | 37.4 |
| RAVDESS-only (C=0.1) | ravdess | 1040 | 71.6% | 71.3 |
| RAVDESS-only (C=0.1) | cremad | 6294 | 30.3% | 29.9 |
| RAVDESS + CREMA-D (C=0.1) | overall | 7334 | 68.0% | 68.0 |
| RAVDESS + CREMA-D (C=0.1) | ravdess | 1040 | 69.0% | 68.9 |
| RAVDESS + CREMA-D (C=0.1) | cremad | 6294 | 67.8% | 67.9 |

Per-class F1, pooled, overall: neutral 0.73, happy 0.67, sad 0.58, angry 0.80, fearful 0.63, disgust 0.67

Confusion matrix, pooled, overall (rows = true, columns = predicted; order neutral, happy, sad, angry, fearful, disgust):

```
       neutr  happy    sad  angry  fearf  disgu
 neutr   845     70    142     27     37     38
 happy    81    824     49    102    113     66
   sad   127     47    737     15    187    122
 angry    22     91     12   1002     28     80
 fearf    36    111    213     41    778     56
 disgu    47     65    151     87     85    800
```

## 5-class: neutral, happy, sad, angry, surprised

| Training | Corpus | n | Accuracy | Macro-F1 (classes present) |
|---|---|---|---|---|
| RAVDESS-only (C=0.1) | overall | 5024 | 45.8% | 42.2 |
| RAVDESS-only (C=0.1) | ravdess | 880 | 73.2% | 72.8 |
| RAVDESS-only (C=0.1) | cremad | 4144 | 40.0% | 36.4 |
| RAVDESS + CREMA-D (C=0.1) | overall | 5024 | 78.5% | 78.1 |
| RAVDESS + CREMA-D (C=0.1) | ravdess | 880 | 69.8% | 69.3 |
| RAVDESS + CREMA-D (C=0.1) | cremad | 4144 | 80.3% | 80.2 |

Per-class F1, pooled, overall: neutral 0.76, happy 0.75, sad 0.78, angry 0.85, surprised 0.76

Confusion matrix, pooled, overall (rows = true, columns = predicted; order neutral, happy, sad, angry, surprised):

```
       neutr  happy    sad  angry  surpr
 neutr   885     77    161     30      6
 happy    80    909     90    131     25
   sad   157     71    970     30      7
 angry    36    109     31   1050      9
 surpr     0     16     11      5    128
```

## 4-class: neutral, happy, sad, angry

| Training | Corpus | n | Accuracy | Macro-F1 (classes present) |
|---|---|---|---|---|
| RAVDESS-only (C=0.1) | overall | 4864 | 47.8% | 46.3 |
| RAVDESS-only (C=0.1) | ravdess | 720 | 74.9% | 74.3 |
| RAVDESS-only (C=0.1) | cremad | 4144 | 43.1% | 39.5 |
| RAVDESS + CREMA-D (C=0.1) | overall | 4864 | 78.9% | 78.9 |
| RAVDESS + CREMA-D (C=0.1) | ravdess | 720 | 70.3% | 69.9 |
| RAVDESS + CREMA-D (C=0.1) | cremad | 4144 | 80.4% | 80.3 |

Per-class F1, pooled, overall: neutral 0.76, happy 0.76, sad 0.78, angry 0.85

Confusion matrix, pooled, overall (rows = true, columns = predicted; order neutral, happy, sad, angry):

```
       neutr  happy    sad  angry
 neutr   885     82    159     33
 happy    81    932     91    131
   sad   162     76    966     31
 angry    33    115     32   1055
```

