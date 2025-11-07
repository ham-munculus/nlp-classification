Import libraries


```python
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
import glob
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from nltk.tokenize import sent_tokenize, word_tokenize, regexp_tokenize

from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from nltk.corpus import stopwords

```

**train a text classification model to identify the issue type based on the consumer complaint narrative.**


```python
complaints = pd.read_csv("../data/complaints.csv")
```

### Thought process:

1. clean data
2. tokenize complaints
3. define predictor and target
4. train_test_split
5. vectorize text
6. sentiment analysis
7. train model
8. validation of training 
9. test model
10. Cross validation and metrics


```python
print(f"\n---Head---\n {complaints.head()}\n")
print(f"\n---Tail---\n {complaints.tail()}\n")
print(f"\n---Describe---\n {complaints.describe()}\n")
print(f"---Shape--- \n{complaints.shape}\n")
print(f"\n---NaNs--- \n{complaints.isna().sum()}\n")
print(f"\n---Issue Type value_counts--- \n{complaints['Issue'].value_counts()}")

```

    
    ---Head---
                             Consumer complaint narrative  \
    0  My name is XXXX XXXX this complaint is not mad...   
    1  I searched on XXXX for XXXXXXXX XXXX  and was ...   
    2  I have a particular account that is stating th...   
    3  I have not supplied proof under the doctrine o...   
    4  Hello i'm writing regarding account on my cred...   
    
                                      Issue  
    0  Incorrect information on your report  
    1                         Fraud or scam  
    2  Incorrect information on your report  
    3     Attempts to collect debt not owed  
    4  Incorrect information on your report  
    
    
    ---Tail---
                                  Consumer complaint narrative  \
    353427         Collections account I have no knowledge of   
    353428  Dear CFPB Team, The reason for my complaint is...   
    353429  FRCA violations : Failing to Follow Debt Dispu...   
    353430  My Father, a XXXX XXXX  acquired an HECM rever...   
    353431  I have tried to contact cash app about a fraud...   
    
                                        Issue  
    353427  Attempts to collect debt not owed  
    353428  Attempts to collect debt not owed  
    353429  Attempts to collect debt not owed  
    353430         Struggling to pay mortgage  
    353431                      Fraud or scam  
    
    
    ---Describe---
                                  Consumer complaint narrative  \
    count                                              353432   
    unique                                             353228   
    top     My information was used to obtain an apartment...   
    freq                                                    3   
    
                                           Issue  
    count                                 353432  
    unique                                     5  
    top     Incorrect information on your report  
    freq                                  229305  
    
    ---Shape--- 
    (353432, 2)
    
    
    ---NaNs--- 
    Consumer complaint narrative    0
    Issue                           0
    dtype: int64
    
    
    ---Issue Type value_counts--- 
    Issue
    Incorrect information on your report    229305
    Attempts to collect debt not owed        73163
    Communication tactics                    21243
    Struggling to pay mortgage               17374
    Fraud or scam                            12347
    Name: count, dtype: int64



```python
tokens = []
for complaint in complaints['Consumer complaint narrative']:
    tokens = word_tokenize(complaint)
    tokens = [token.lower() for token in tokens if token not in stopwords.words('english')]
    tokens.append(tokens)

display(tokens)
```


    ---------------------------------------------------------------------------

    KeyboardInterrupt                         Traceback (most recent call last)

    Cell In[14], line 4
          2 for complaint in complaints['Consumer complaint narrative']:
          3     tokens = word_tokenize(complaint)
    ----> 4     tokens = [token.lower() for token in tokens if token not in stopwords.words('english')]
          5     tokens.append(tokens)
          7 display(tokens)


    File ~/Documents/projects/nss/nss_projects/nlp-02-classification-DrewRichard7/.venv/lib/python3.12/site-packages/nltk/corpus/reader/wordlist.py:20, in WordListCorpusReader.words(self, fileids, ignore_lines_startswith)
         18 def words(self, fileids=None, ignore_lines_startswith="\n"):
         19     return [
    ---> 20         line
         21         for line in line_tokenize(self.raw(fileids))
         22         if not line.startswith(ignore_lines_startswith)
         23     ]


    KeyboardInterrupt: 

