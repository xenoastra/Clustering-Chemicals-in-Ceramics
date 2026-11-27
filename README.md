# Clustering-Chemicals-in-Ceramics
A Python-based project using K-Means and hierarchical clustering to identify patterns in ceramic chemical compositions, with PCA for dimensionality reduction and visualization using unsupervised Machine learning
The goal is to investigate whether the ceramic samples can be grouped based on similarities in their chemical cmposition.

## Setup & Demo
1. Run the following pip commands to ensure you have all the modules needed
```
pip install pandas numpy matplotlib scikit-learn scipy
pip install pandas numpy matplotlib scikit-learn scipy
```
2. Download the Python File "clusteringceramics.py" and the "Chemical Composion of Ceramic.csv"
Keep the two files in a folder called "data"

3. Run the File "clusteringceramics.py"

   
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
