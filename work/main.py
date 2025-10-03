import pandas as pd
f = pd.read_csv('./../../Downloads/clown.tsv', sep="\t")
res = f[["OUTPUT:result"]]
orig = pd.read_csv("./../../Downloads/photocontacts/sample_submission.csv")
