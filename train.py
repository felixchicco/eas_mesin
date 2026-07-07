import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==========================
# Membaca Dataset
# ==========================
df = pd.read_csv("german_credit_data.csv")

# Menghapus kolom yang tidak diperlukan
df.drop(columns=["Unnamed: 0"], inplace=True)

# Mengisi Missing Value
df["Saving accounts"] = df["Saving accounts"].fillna("Unknown")
df["Checking account"] = df["Checking account"].fillna("Unknown")

# ==========================
# Encoding
# ==========================
le = LabelEncoder()

kolom_kategori = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose"
]

for kolom in kolom_kategori:
    df[kolom] = le.fit_transform(df[kolom])

# ==========================
# Normalisasi
# ==========================
scaler = StandardScaler()
X = scaler.fit_transform(df)

# ==========================
# K-Means (k = 3)
# ==========================
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster = kmeans.fit_predict(X)

# Menambahkan hasil cluster ke dataset
df["Cluster"] = cluster

# ==========================
# Evaluasi
# ==========================
score = silhouette_score(X, cluster)

print("Silhouette Score :", score)

print("\nJumlah data tiap cluster:")
print(df["Cluster"].value_counts())

print("\n5 Data Pertama:")
print(df.head())
# ==========================
# Menyimpan Model
# ==========================

joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel berhasil disimpan!")