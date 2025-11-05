import numpy as np
from sklearn.model_selection import train_test_split
from kernel_ridge_regression import KRR
import matplotlib.pyplot as plt
import sys

path = "datasets/"
def load_coordinates(file:str):
    with open(path + file, "r") as f:
        np_array = np.loadtxt(f, dtype=np.float32)
    return np_array

def mse(true, pred):
    print(np.mean((true - pred)**2))

def plot_graph(X, y, y_pred, model: str, data: str):
    plt.scatter(X, y, color='blue', label="True")
    plt.scatter(X, y_pred, color='red', label="Predicted")
    plt.title(f'{model.title()} {data.title()}')
    plt.legend(loc="upper left")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

def problem_6_crescent():
    crescent_x = load_coordinates("crescent_x.txt")
    crescent_y = load_coordinates("crescent_y.txt")

    crescent_x_train, crescent_x_test, crescent_y_train, crescent_y_test = train_test_split(crescent_x, crescent_y, test_size=0.2)
    crescent_x_train = crescent_x_train.reshape(-1, 1)
    crescent_x_test = crescent_x_test.reshape(-1, 1)
    crescent_y_train = crescent_y_train.reshape(-1, 1)
    crescent_y_test = crescent_y_test.reshape(-1, 1)

    ## TODO: Fit crescent x to crescent y (Linear, Poly, RBF)
    krr = KRR('linear', 1.0)
    krr.fit(crescent_x_train, crescent_y_train)

    ## TODO: Evaluate each regressor via MSE loss
    crescent_train_pred = krr.predict(crescent_x_train)
    crescent_test_pred = krr.predict(crescent_x_test)
    mse(crescent_y_train, crescent_train_pred)
    mse(crescent_y_test, crescent_test_pred)

    ## TODO: Plot true crescent x / pred crescent Y (RED) | True Crescent X / True Crescent Y (Blue)
    plot_graph(crescent_x_train, crescent_y_train, crescent_train_pred, 'linear', 'crescent training')
    plot_graph(crescent_x_train, crescent_y_train, crescent_train_pred, 'linear', 'crescent test')

    # TODO: Fit crescent x to crescent y (Linear, Poly, RBF)
    sigma = 0.0050
    gamma = 1/(2*sigma**2)
    rbf_krr = KRR('rbf', 0.006, gamma=gamma)
    rbf_krr.fit(crescent_x_train, crescent_y_train)

    ## TODO: Evaluate each regressor via MSE loss
    crescent_train_pred = rbf_krr.predict(crescent_x_train)
    crescent_test_pred = rbf_krr.predict(crescent_x_test)
    mse(crescent_y_train, crescent_train_pred)
    mse(crescent_y_test, crescent_test_pred)

    ## TODO: Plot true crescent x / pred crescent Y (RED) | True crescent X / True crescent Y (Blue)
    plot_graph(crescent_x_train, crescent_y_train, crescent_train_pred, 'rbf', 'crescent training')
    plot_graph(crescent_x_test, crescent_y_test, crescent_test_pred, 'rbf', 'crescent test')


    poly_krr = KRR('polynomial', 0.1, gamma=0.4, degree=2, coef0= 0.25)

    poly_krr.fit(crescent_x_train, crescent_y_train)

    ## TODO: Evaluate each regressor via MSE loss
    crescent_train_pred = poly_krr.predict(crescent_x_train)
    crescent_test_pred = poly_krr.predict(crescent_x_test)
    mse(crescent_y_train, crescent_train_pred)
    mse(crescent_y_test, crescent_test_pred)

    ## TODO: Plot true crescent x / pred crescent Y (RED) | True crescent X / True crescent Y (Blue)
    plot_graph(crescent_x_train, crescent_y_train, crescent_train_pred, 'polynomial', 'crescent training')
    plot_graph(crescent_x_test, crescent_y_test, crescent_test_pred, 'polynomial', 'crescent test')

def problem_6_wave():
    wave_x = load_coordinates("wave_x.txt")
    wave_y = load_coordinates("wave_y.txt")
    ## TODO: Fit wave x to wave y (Linear, Poly, RBF)
    wave_x_train, wave_x_test, wave_y_train, wave_y_test = train_test_split(wave_x, wave_y, test_size=0.2)
    wave_x_train = wave_x_train.reshape(-1, 1)
    wave_x_test = wave_x_test.reshape(-1, 1)
    wave_y_train = wave_y_train.reshape(-1, 1)
    wave_y_test = wave_y_test.reshape(-1, 1)

    ## TODO: Fit wave x to wave y (Linear, Poly, RBF)
    linear_krr = KRR('linear', 1.0)
    linear_krr.fit(wave_x_train, wave_y_train)

    ## TODO: Evaluate each regressor via MSE loss
    wave_train_pred = linear_krr.predict(wave_x_train)
    wave_test_pred = linear_krr.predict(wave_x_test)
    mse(wave_y_train, wave_train_pred)
    mse(wave_y_test, wave_test_pred)

    ## TODO: Plot true wave x / pred wave Y (RED) | True wave X / True wave Y (Blue)
    plot_graph(wave_x_train, wave_y_train, wave_train_pred, 'linear', 'wave training')
    plot_graph(wave_x_train, wave_y_train, wave_train_pred, 'linear', 'wave test')  
  
    sigma = 0.007
    gamma = 1/(2*sigma**2)
    # TODO: Fit wave x to wave y (Linear, Poly, RBF)
    rbf_krr = KRR('rbf', 0.003, gamma=gamma)
    rbf_krr.fit(wave_x_train, wave_y_train)

    ## TODO: Evaluate each regressor via MSE loss
    wave_train_pred = rbf_krr.predict(wave_x_train)
    wave_test_pred = rbf_krr.predict(wave_x_test)
    mse(wave_y_train, wave_train_pred)
    mse(wave_y_test, wave_test_pred)

    ## TODO: Plot true wave x / pred wave Y (RED) | True wave X / True wave Y (Blue)
    plot_graph(wave_x_train, wave_y_train, wave_train_pred, 'rbf', 'wave training')
    plot_graph(wave_x_test, wave_y_test, wave_test_pred, 'rbf', 'wave test')

    poly_krr = KRR('polynomial', 0.001, gamma=0.4, degree=3, coef0= 0.15)

    poly_krr.fit(wave_x_train, wave_y_train)

    ## TODO: Evaluate each regressor via MSE loss
    wave_train_pred = poly_krr.predict(wave_x_train)
    wave_test_pred = poly_krr.predict(wave_x_test)
    mse(wave_y_train, wave_train_pred)
    mse(wave_y_test, wave_test_pred)

    ## TODO: Plot true wave x / pred wave Y (RED) | True wave X / True wave Y (Blue)
    plot_graph(wave_x_train, wave_y_train, wave_train_pred, 'polynomial', 'wave training')
    plot_graph(wave_x_test, wave_y_test, wave_test_pred, 'polynomial', 'wave test')




if __name__=="__main__":
    # problem_6_crescent()    
    problem_6_wave()
    