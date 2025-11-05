from problem_1 import spambase_data_handling
from problem_3 import digits_data_handling
import numpy as np
from sklearn.metrics import pairwise_distances, pairwise_kernels
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
from sklearn.model_selection import train_test_split
from knn import KNN

k_s = [1, 3, 7]

def print_accuracy(true, pred, t:str):
    print(f"{t.title()} Accuracy: ", np.mean(true==pred))

def spambase_part_a():
    X, y = spambase_data_handling()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    pairwise = ["euclidean", "cosine"]
    for distance in pairwise:
        print(f"{distance.title()}")
        for k in k_s:
            knn = KNN(X_train, y_train, k, dist=distance)
            y_train_pred = knn.predict(X_train)
            y_test_pred = knn.predict(X_test)
            print(f"{k} neighbour(s)")
            print_accuracy(y_train, y_train_pred, "train")
            print_accuracy(y_test, y_test_pred, "test")
    

def digits_part_a():
    X_train, X_test, y_train, y_test = digits_data_handling()
    X_train, y_train = X_train[:12000, :], y_train[:12000]
    print("Cosine")
    kernels = ["rbf", "polynomial"]
    for k in k_s:
        knn = KNN(X_train, y_train, k=k, dist="cosine")
        y_train_pred = knn.predict(X_train)
        y_test_pred = knn.predict(X_test)
        print(f"{k} neighbour(s)")
        print_accuracy(y_train, y_train_pred, "train")
        print_accuracy(y_test, y_test_pred, "test")
    
    for kernel in kernels:
        print(f"{kernel.title()}")
        for k in k_s:
            knn = KNN(X_train, y_train, k, kernel=kernel, degree=2)
            y_train_pred = knn.predict(X_train)
            y_test_pred = knn.predict(X_test)
            print(f"{k} neighbour(s)")
            print_accuracy(y_train, y_train_pred, "train")
            print_accuracy(y_test, y_test_pred, "test")

def spambase_part_b():
    X, y = spambase_data_handling()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

    print("Euclidean")
    knn = KNN(X_train, y_train, k=None, radius=1.5, dist="euclidean")

    # Make predictions
    train_pred = knn.predict(X_train, exclude_self=True)
    test_pred = knn.predict(X_test, exclude_self=False)

    print_accuracy(y_train, train_pred, "train")
    print_accuracy(y_test, test_pred, "test")

def digits_part_b():
    X_train, X_test, y_train, y_test = digits_data_handling()
    X_train, y_train = X_train[:12000, :], y_train[:12000]

    knn = KNN(X_train, y_train, radius=0.05, dist="cosine")
    train_pred = knn.predict(X_train, exclude_self=True)
    test_pred = knn.predict(X_test, exclude_self=False)
    print("Digits Cosine KNN")

    print_accuracy(y_train, train_pred, "train")
    print_accuracy(y_test, test_pred, "test")

def density_estimator(m_c, kernel: str, X, z):
    K = pairwise_kernels(z, X, metric=kernel, gamma=1.0)
    return np.sum(K, axis = 1) / m_c

def spambase_part_c():
    X, y = spambase_data_handling()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    X_train_0  = []
    X_train_1 = []
    for i in range(len(X_train)):
        if y_train[i] == 0:
            X_train_0.append(X_train[i])
        else:
            X_train_1.append(X_train[i])
    X_train_0 = np.array(X_train_0)
    X_train_1 = np.array(X_train_1)
    m, n = X_train.shape

    # Class priors
    m_0, n_0 = X_train_0.shape
    m_1, n_1 = X_train_1.shape
    p_0 = m_0 / m
    p_1 = m_1 / m

    # Compute P(z|C) for each class using KDE
    p_z_given_0 = density_estimator(m_0, kernel='rbf', X = X_train_0, z = X_train)
    p_z_given_1 = density_estimator(m_1, kernel='rbf', X = X_train_1, z = X_train)

    log_posterior_0 = np.log(p_z_given_0) + np.log(p_0)
    log_posterior_1 = np.log(p_z_given_1) + np.log(p_1)
    
    train_pred = (log_posterior_1 > log_posterior_0).astype(int)

    # Repeat for test data
    p_z_given_0 = density_estimator(m_0, kernel='rbf', X = X_train_0, z = X_test)
    p_z_given_1 = density_estimator(m_1, kernel='rbf', X = X_train_1, z = X_test)

    log_posterior_0 = np.log(p_z_given_0) + np.log(p_0)
    log_posterior_1 = np.log(p_z_given_1) + np.log(p_1)
    
    test_pred = (log_posterior_1 > log_posterior_0).astype(int)
    print("KDE Spambase")
    print("Train Accuracy:")
    print(np.mean(y_train == train_pred))
    print("Test Accuracy:")
    print(np.mean(y_test == test_pred))

if __name__ == "__main__":
    spambase_part_a()
    digits_part_a()
    spambase_part_b()
    digits_part_b()
    spambase_part_c()