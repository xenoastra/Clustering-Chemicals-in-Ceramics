# Clustering-Chemicals-in-Ceramics
A Python-based project using K-Means and hierarchical clustering to identify patterns in ceramic chemical compositions, with PCA for dimensionality reduction and visualization using unsupervised Machine learning
The goal is to investigate whether the ceramic samples can be grouped based on similarities in their chemical composition.

## Setup & Demo
1. Run the following pip commands to ensure you have all the modules needed
```
pip install pandas numpy matplotlib scikit-learn scipy
```
2. Download the Python File "clusteringceramics.py" and the "Chemical Composion of Ceramic.csv"
Keep the two files in a folder called "data"

3. Run the File "clusteringceramics.py"
You will see three graphs:

### Elbow Method
<img width="724" height="575" alt="Screenshot 2026-11-26 225821" src="https://github.com/user-attachments/assets/08e37cb3-bfb1-4530-8380-31051e11ed71" />

This graph evaluates different numbers of clusters (k) by measuring inertia, which represents the within-cluster variation. Inertia decreases significantly from 1 to 3 clusters, but the reduction becomes more gradual beyond k=3. This suggests that 3 clusters provide a reasonable balance between grouping similar samples and avoiding unnecessary additional clusters.

### K-Means Clustering with PCA
<img width="859" height="777" alt="Screenshot 2026-11-27 105157" src="https://github.com/user-attachments/assets/c10e9f54-f415-4a8d-905f-b41c9d0a678d" />

I applied K-Means clustering to group ceramic samples based on similarities in their chemical compositions. Since the dataset contains multiple chemical measurements, I used Principal Component Analysis (PCA) to reduce the data to two dimensions so that the results could be visualized. Each dot represents a ceramic sample, and its color indicates which of the three clusters it was assigned to. The stars represent the cluster centroids and the dashed circles are the clusters for each group.

### Hierarchical Clustering Dendrogram
<img width="1423" height="771" alt="Screenshot 2026-11-27 105202" src="https://github.com/user-attachments/assets/b60c9c51-21cb-492c-9c86-3be7c289d41b" />

The dendrogram illustrates how samples are progressively grouped together based on their chemical similarities. Samples that merge at lower distances are more similar, while groups that merge at higher distances have greater differences in their chemical compositions. I used Ward's linkage method, which combines groups while minimizing the increase in within-cluster variation. This provides another perspective on the relationships between the ceramic samples, complementing the K-Means analysis.

## Results & Analysis
The goal of this project was to explore whether ceramic samples could be grouped based on their chemical compositions without relying on predefined classifications. By combining K-Means clustering, PCA, and hierarchical clustering, I was able to explore patterns and similarities within the dataset.

## Features
- **Data Preprocessing:** Removes non-numeric identifying columns and standardizes chemical composition data using StandardScaler.
- **Dimensionality Reduction:** Applies Principal Component Analysis (PCA) to transform chemical composition data into two-dimensional representations for visualization.
- **K-Means Clustering:** Uses K-Means to group ceramic samples based on similarities in their chemical compositions.
- **Elbow Method:** Evaluates clustering inertia across different values of k to help determine an appropriate number of clusters.
- **Hierarchical Clustering:** Uses Ward's linkage method to visualize relationships between ceramic samples through a dendrogram.

## Future Improvements

- **Cluster Evaluation:** Implement Silhouette Score and additional evaluation metrics to assess clustering quality and determine an appropriate number of clusters.
- **Interactive Visualizations:** Develop interactive plots to explore ceramic samples, chemical measurements, and cluster assignments.
- **Advanced PCA Analysis:** Explore additional principal components and 3D visualizations to better understand patterns in the dataset.
- **Additional Clustering Algorithms:** Experiment with DBSCAN and Gaussian Mixture Models to compare alternative clustering approaches.
- **Chemical Composition Analysis:** Expand the analysis using correlation heatmaps and feature comparisons to better understand the chemical characteristics of each cluster.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SciPy
