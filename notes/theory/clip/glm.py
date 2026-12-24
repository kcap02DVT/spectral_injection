import numpy as np
from scipy.optimize import minimize
def binom_glm(X, succ, n):
    X=np.c_[np.ones(len(X)), X]
    def nll(b):
        eta=X@b; return -(succ*eta - n*np.logaddexp(0,eta)).sum()
    r=minimize(nll, np.zeros(X.shape[1]), method="BFGS")
    H=r.hess_inv; return r.x, np.sqrt(np.diag(H)), 2*r.fun+2*X.shape[1]
