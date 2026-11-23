import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_L_CACHE={}


def _second_diff(m):
    #gives hs x[i]-2*x(i+1)+x[i+2]?
    return sp.diags([np.ones(m-2), -2*np.ones(m-2), np.ones(m-2)], [0, 1, 2], shape=(m-2, m))

def _second_diff_neumann(m):
    D = sp.diags([np.ones(m-1), -2*np.ones(m), np.ones(m-1)], [-1, 0, 1], format='lil')
    D[0, 0] = -1; D[-1, -1] = -1
    return D.tocsr()

def build_laplacian(h, w):
    Lx=sp.kron(sp.eye(h), _second_diff_neumann(w))
    Ly=sp.kron(_second_diff_neumann(h), sp.eye(w).tocsr())
    return Lx + Ly


def _get_ltl(h, w):
    if (h, w) not in _L_CACHE:
        L=build_laplacian(h, w)
        _L_CACHE[(h, w)]=(L.T@L).tocsr()
    return _L_CACHE[(h, w)]


def _cg(A, b, tol, maxiter):
    try:
        x, info=spla.cg(A, b, rtol=tol, maxiter=maxiter)
    except TypeError:
        x, info=spla.cg(A, b, tol=tol, maxiter=maxiter)
    return x, info


def tikhonov(noisy, lam=0.1, tol=1e-6, maxiter=500):
    #Solves  the fomulat in the slides! using conjugate gradient
    h, w=noisy.shape
    LtL=_get_ltl(h, w)
    A=(sp.eye(h*w, format='csr')+lam*LtL).tocsr()
    x, info=_cg(A, noisy.ravel().astype(np.float64), tol, maxiter)
    return np.clip(x.reshape(h, w), 0.0, 1.0)
