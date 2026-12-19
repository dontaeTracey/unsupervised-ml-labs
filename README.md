# Unsupervised Machine Learning Labs

Two hands-on unsupervised learning projects in Python: customer segmentation with **K-Means clustering**, and dimensionality reduction with **PCA**. Both were completed individually for AAI3001 Unsupervised Machine Learning at the University of Technology, Jamaica (2026).

**Skills shown:** exploratory data analysis, data cleaning and outlier handling, feature scaling, K-Means and the elbow method, cluster profiling, PCA and explained variance, visual interpretation of results.

**Tools:** Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, Google Colab.

| Project | Dataset | Method | Notebook |
|---|---|---|---|
| Customer segmentation | Online Retail II (UCI), 525k transactions | K-Means | [01_kmeans_customer_segmentation.ipynb](notebooks/01_kmeans_customer_segmentation.ipynb) |
| Spotify tracks in 2D | Spotify Tracks Dataset, 114k tracks | PCA | [02_pca_spotify_tracks.ipynb](notebooks/02_pca_spotify_tracks.ipynb) |

---

## 1. Customer segmentation with K-Means

**Question:** what kinds of buying behaviour show up in a year of transactions from a UK online gift retailer?

**Data:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), sheet "Year 2009-2010": 525,461 transactions with quantity, unit price, customer ID and country.

**Steps**
1. Explored the data: about 108k rows had no customer ID, 6,771 rows were duplicates, and quantity and price were extremely right-skewed, with returns showing as negative values.
2. Cleaned it: dropped rows without a customer ID, removed duplicates, filtered out returns and zero prices, and capped quantity at 500 and price at 50 to limit extreme outliers.
3. Scaled quantity and price with `StandardScaler` so both features count equally in the distance calculation.
4. Ran the elbow method (k = 1 to 10). On the uncleaned data, K-Means put almost everything into one cluster, which showed that outliers had to be handled first.
5. Fit K-Means with k = 5 on the cleaned data (`random_state=42`) and profiled each cluster by its average quantity and price.

![Elbow plot](images/lab1_elbow.png)

**Result:** five segments with a clear inverse relationship between price and quantity.

![Five customer segments by average quantity and price](images/lab1_segments.png)

| Segment | Avg quantity | Avg price | Transactions |
|---|---|---|---|
| Standard retail customers | 8.1 | 2.01 | 323,615 |
| Occasional shoppers | 3.4 | 8.63 | 57,714 |
| Bulk retailers | 81.9 | 1.28 | 16,501 |
| Wholesale buyers | 365.3 | 1.03 | 2,096 |
| Premium shoppers | 2.3 | 42.08 | 990 |

![Clusters before and after outlier handling](images/lab1_clusters_before_after.png)

![Average quantity and price per cluster](images/lab1_cluster_profiles.png)

**Takeaway:** most purchases are small, low-priced retail orders, while small wholesale and premium groups behave very differently. That points to loyalty offers for the large retail base, tiered discounts to move bulk retailers toward wholesale volumes, and stock planning around the high-volume items those buyers favour.

---

## 2. Dimensionality reduction with PCA

**Question:** can the numeric audio and track features be squeezed into 2 dimensions and still show meaningful differences between songs?

**Data:** [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset): 114,000 tracks across 125 genres, with features such as danceability, energy, loudness, acousticness, tempo and popularity.

**Steps**
1. Explored the structure: 21 columns, almost no missing values (one row missing artist, album and track name).
2. Dropped the row-number column and the text columns (track ID, artist, album, track name, genre), removed the incomplete row, and standardised the 15 numeric features.
3. Applied PCA with 2 components and reported the explained variance.
4. Plotted the 2D result, then coloured three contrasting genres (classical, death metal, pop) to check whether the components capture real differences in sound.

**Result:** the first two components keep **30.3%** of the variance (PC1 20.0%, PC2 10.3%). Even so, genres separate clearly: classical sits on the negative side of PC1, away from pop and death metal, and PC2 separates death metal from pop.

PC1 broadly measures loud, energetic tracks against quiet, acoustic ones. PC2 broadly measures danceable, upbeat tracks against long, instrumental ones.

![All tracks after PCA, shown as a density map](images/lab2_pca_all_tracks.png)

![PCA coloured by genre](images/lab2_pca_by_genre.png)

**Takeaway:** a 2D view loses detail, but it still shows the main structure in the data, which makes it useful for visualisation and as a starting point for clustering. The trade-off is that each component mixes many original features, so it is harder to say which single feature drives a pattern.

---

## How to run

1. Download the datasets into the `data/` folder (links and file names are in [data/README.md](data/README.md)).
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Open the notebooks from the `notebooks/` folder in Jupyter or Google Colab and run them top to bottom. The saved outputs are already in the notebooks if you only want to read them.

## Repository layout

```
notebooks/   the two lab notebooks, with outputs
images/      key charts used in this README
data/        download instructions (datasets are not stored in the repo)
```
