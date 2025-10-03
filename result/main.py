import pandas as pd

df = pd.read_csv("./input1.tsv", sep="\t")
dp = pd.read_csv("./train_images.csv")
ip = dp[["image"]]
ip = ip[(ip.image >= 800000) & (ip.image <= 809371)]
im = df[["OUTPUT:result"],ip]
#im["OUTPUT:result"]=df["OUTPUT:result"]
im.to_csv("OUTPUT.tsv", index=False, sep="\t")
