import numpy as np
from sympy import Matrix

# Data format: Columns are features/variables (X, Y, Z), Rows are samples
data = np.array([
    [1, 2],
    [3, 3],
    [3, 5],
    [5, 4],
    [5, 6],
    [6, 5],
    [8, 7],
    [9, 8]
])

print("the data")
print(data)
print("")

# Use rowvar=False because features are in columns
cov_matrix = np.cov(data, rowvar=False)
cov_matrix = np.round(cov_matrix, 2)
print("covariance matrix \n",cov_matrix)
print("")

A = Matrix(cov_matrix)

eigenvalues = A.eigenvals()
eigenvalues = list(eigenvalues.keys())
eigenvalues.sort(reverse=True)
eigenvalues = np.array(eigenvalues, dtype=float)
eigenvalues = np.round(eigenvalues, 2)

print("eigenvalues: \n", eigenvalues)
print("")

eigenvectors = A.eigenvects()
eigenvectors.sort(reverse=True)

eigenvectors = [list(vecs[0]) for _, _, vecs in eigenvectors]

eigenvectors = np.array(eigenvectors) # converting `a` to numpyarray
eigenvectors = eigenvectors.T
eigenvectors = np.array(eigenvectors, dtype=np.float64)
eigenvectors = np.round(eigenvectors, 2)

print("eigenvectors: \n", eigenvectors)
print("")


col_means = np.mean(data, axis=0)
normalized_matrix = data - col_means

print("normalized matrix: \n", normalized_matrix)
print("")

#pca = np.matmul(normalized_matrix,eigenvectors)

pca = normalized_matrix @ eigenvectors
pca=np.round(pca, 2)

#pca = pca.astype(float)
#pca = np.round(pca, 1)

print("pca:")
print(pca)

