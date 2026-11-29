# Cross-validation comparison (RAVDESS actors 01-20, 5 actor-grouped folds)

| Model | CV accuracy (mean ± sd) | CV macro-F1 (mean ± sd) | Pooled accuracy | Pooled macro-F1 | 5-class accuracy | 5-class macro-F1 |
|---|---|---|---|---|---|---|
| CNN C0: Current recipe: global normalisation, no dropout, no augmentation | 0.447 ± 0.106 | 0.426 ± 0.120 | 0.447 | 0.431 | 0.566 | 0.514 |
| CNN C1: Waveform augmentation + SpecAugment + dropout, global normalisation | 0.294 ± 0.108 | 0.244 ± 0.106 | 0.294 | 0.262 | 0.453 | 0.356 |
| CNN C2: Waveform augmentation + SpecAugment + dropout, per-utterance normalisation | 0.259 ± 0.054 | 0.213 ± 0.058 | 0.259 | 0.233 | 0.376 | 0.275 |
| Wav2Vec2-base frozen + logistic regression (last_layer_mean_std) | 0.545 ± 0.041 | 0.538 ± 0.044 | 0.545 | 0.541 | 0.631 | 0.627 |
| Wav2Vec2-base frozen + logistic regression (layer_average_mean) | 0.668 ± 0.062 | 0.670 ± 0.057 | 0.667 | 0.670 | 0.720 | 0.715 |
| Wav2Vec2-base frozen + logistic regression (layer6_mean) | 0.638 ± 0.036 | 0.635 ± 0.030 | 0.638 | 0.635 | 0.681 | 0.674 |

Pooled = every clip scored once across the five folds. 5-class: neutral = neutral + calm; fearful and disgust dropped; renormalised.

## Confusion matrix (pooled, 8 classes): CNN C0: Current recipe: global normalisation, no dropout, no augmentation

```
          neutra   calm  happy    sad  angry fearfu disgus surpri
   neutral    40     19      2      7      0      2      1      9
      calm    31     95      0     16      0      7      6      5
     happy    19      6     27     14     14     27     12     41
       sad    33     29      3     38      2     15     17     23
     angry     4      5     18      6     69     20     18     20
   fearful    11      4      6     17      6     74     12     30
   disgust    16     16      1     13      4      7     84     19
 surprised    10      5      1      5      0     14     16    109
```

5-class confusion (order neutral, happy, sad, angry, surprised):

```
          neutra  happy    sad  angry surpri
   neutral   211      2     12      0     15
     happy    32     36     19     27     46
       sad    88      4     37      8     23
     angry    13     18      9     91     29
 surprised    24      2      5      6    123
```

## Confusion matrix (pooled, 8 classes): CNN C1: Waveform augmentation + SpecAugment + dropout, global normalisation

```
          neutra   calm  happy    sad  angry fearfu disgus surpri
   neutral    29     16      0     10      0      0      0     25
      calm    26     81      0     18      4      1      8     22
     happy    10     11     30      2     38      2      9     58
       sad    20     49      7     14     10      0     15     45
     angry     1      7     23      0     79      2     12     36
   fearful    16      8     22      6     51      3     10     44
   disgust    10     34     14      5     13      3     31     50
 surprised    11      4     22     14     14      0      9     86
```

5-class confusion (order neutral, happy, sad, angry, surprised):

```
          neutra  happy    sad  angry surpri
   neutral   227      1      0      4      8
     happy    48     28      0     39     45
       sad   119     12      1     10     18
     angry    23     28      0     80     29
 surprised    61     22      0     14     63
```

## Confusion matrix (pooled, 8 classes): CNN C2: Waveform augmentation + SpecAugment + dropout, per-utterance normalisation

```
          neutra   calm  happy    sad  angry fearfu disgus surpri
   neutral    37     14      3      1      0      0      6     19
      calm    30     74      6      0      2      4     33     11
     happy    47     15     10      1     16     23     26     22
       sad    56     31      2      2     20     14     25     10
     angry    22     12      7      1     40     21     44     13
   fearful    42      7     16      4     28     27      5     31
   disgust    12     29      1      0     25      6     79      8
 surprised    55      6     12      0     15     12     18     42
```

5-class confusion (order neutral, happy, sad, angry, surprised):

```
          neutra  happy    sad  angry surpri
   neutral   203      6      0     10     21
     happy    90     13      0     33     24
       sad   105      2      0     39     14
     angry    58     11      0     75     16
 surprised    90      3      0     27     40
```

## Confusion matrix (pooled, 8 classes): Wav2Vec2-base frozen + logistic regression (last_layer_mean_std)

```
          neutra   calm  happy    sad  angry fearfu disgus surpri
   neutral    38     12      7     15      3      3      1      1
      calm    12     99      5     32      3      2      5      2
     happy    12      4     78     14      8     19      6     19
       sad    11     29     12     78      1     15      5      9
     angry     1      2     13      5    102      9     15     13
   fearful     2      6     12     15      4     99      1     21
   disgust     6      9      7     14     23      2     88     11
 surprised     4      4     18     11      6     37      8     72
```

5-class confusion (order neutral, happy, sad, angry, surprised):

```
          neutra  happy    sad  angry surpri
   neutral   166     15     49      6      4
     happy    18     87     19     13     23
       sad    44     16     88      2     10
     angry     4     19      6    117     14
 surprised    12     22     19     10     97
```

## Confusion matrix (pooled, 8 classes): Wav2Vec2-base frozen + logistic regression (layer_average_mean)

```
          neutra   calm  happy    sad  angry fearfu disgus surpri
   neutral    54     10      3     11      2      0      0      0
      calm     8    119     10     19      1      1      2      0
     happy     8      2    100     18      8     12      2     10
       sad     9     22     16     81      1     25      4      2
     angry     1      1     13      4    115      5     13      8
   fearful     0      5     10     18      2    112      1     12
   disgust     2      4      4     16      8      4    119      3
 surprised     0      5     13     10      5     18      8    101
```

5-class confusion (order neutral, happy, sad, angry, surprised):

```
          neutra  happy    sad  angry surpri
   neutral   195     12     30      3      0
     happy    10    103     24      8     15
       sad    38     22     91      1      8
     angry     5     13      6    126     10
 surprised     5     17     14      5    119
```

## Confusion matrix (pooled, 8 classes): Wav2Vec2-base frozen + logistic regression (layer6_mean)

```
          neutra   calm  happy    sad  angry fearfu disgus surpri
   neutral    44     13      2     18      2      1      0      0
      calm     9    116      4     25      2      1      3      0
     happy    10      1     90     13     10     13      4     19
       sad    14     26     14     79      4     16      6      1
     angry     2      1     10      8    117      4      8     10
   fearful     0      4      7     17      3    116      0     13
   disgust     2     10      3     19     10      4    102     10
 surprised     0      4     19      9      6     13      7    102
```

5-class confusion (order neutral, happy, sad, angry, surprised):

```
          neutra  happy    sad  angry surpri
   neutral   186      6     42      6      0
     happy    13     93     20     12     22
       sad    42     21     85      7      5
     angry     5     10     10    124     11
 surprised     6     26     11      6    111
```

