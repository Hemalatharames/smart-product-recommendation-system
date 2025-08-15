import pandas as pd
df = pd.read_csv("products.csv")
print("Original number of rows:", len(df))
df_cleaned = df.drop_duplicates(subset=["name"], keep="first")
print("After removing duplicates:", len(df_cleaned))
df_cleaned.to_csv("products_cleaned.csv", index=False)
print("Cleaned dataset saved as products_cleaned.csv")
