# Clustering-Chemicals-in-Ceramics
A Python-based project using K-Means and hierarchical clustering to identify patterns in ceramic chemical compositions, with PCA for dimensionality reduction and visualization using unsupervised Machine learning
The goal is to investigate whether the ceramic samples can be grouped based on similarities in their chemical cmposition.

## Setup & Demo
1. Run the following pip commands to ensure you have all the modules needed
```
pip install pandas numpy matplotlib scikit-learn scipy
```
2. Download the Python File "clusteringceramics.py" and the "Chemical Composion of Ceramic.csv"
Keep the two files in a folder called "data"

3. Run the File "clusteringceramics.py"
You will see two graphs
A) Elbow Method
<img width="724" height="575" alt="Screenshot 2026-11-26 225821" src="https://github.com/user-attachments/assets/08e37cb3-bfb1-4530-8380-31051e11ed71" />
This graph evaluates different numbers of clusters (k) by measuring inertia, which represents the within-cluster variation. Inertia decreases significantly from 1 to 3 clusters, but the reduction becomes more gradual beyond k=3. This suggests that 3 clusters provide a reasonable balance between grouping similar samples and avoiding unnecessary additional clusters.
   
## Features
- **Data Preprocessing:** Removes non-numeric identifying columns and standardizes chemical composition data using StandardScaler.
- **Dimensionality Reduction:** Applies Principal Component Analysis (PCA) to transform chemical composition data into two-dimensional representations for visualization.
- **K-Means Clustering:** Uses K-Means to group ceramic samples based on similarities in their chemical compositions.
- **Elbow Method:** Evaluates clustering inertia across different values of k to help determine an appropriate number of clusters.
- **Hierarchical Clustering:** Uses Ward's linkage method to visualize relationships between ceramic samples through a dendrogram.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SciPy
