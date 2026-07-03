## PCA Step by Step
This python app is made for educational purpose. It takes a matrix, columns as features rows as samples, first calculates covariance matrix, then finds the eigenvalues and eigenmatrices. Finally it multiplies normalised matrix with eigenvectors to find principal components.

create virtual environment
```
python3 -m venv venv
```
activate virtual environment
```
source venv/bin/activate
```
install dependencies
```
pip install -r requirements.txt
```
to run the application, set the "data" variable according to your needs
```
python3 pca.py
```
