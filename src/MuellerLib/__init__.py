import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random
from tqdm import tqdm
import os
from lmfit.models import Model
from lmfit.model import save_modelresult, load_modelresult
from tifffile import imwrite, imread, TiffFile
import re
from scipy.ndimage import convolve


def MuellerRetarder(delta, theta):
    """
    Returns the Mueller matrix of a retarder with delta as the phase difference and theta as the orientation angle.
    Both in terms of degrees !!!!
    """
    delta_rad = np.deg2rad(delta)
    theta_rad = np.deg2rad(theta)

    c_delta = np.cos(delta_rad)
    s_delta = np.sin(delta_rad)
    c2_theta = np.cos(2 * theta_rad)
    s2_theta = np.sin(2 * theta_rad)

    M = np.array([
        [1, 0, 0, 0],
        [0, c2_theta**2 + s2_theta**2 * c_delta, c2_theta * s2_theta * (1 - c_delta), s2_theta * s_delta],
        [0, c2_theta * s2_theta * (1 - c_delta), s2_theta**2 + c2_theta**2 * c_delta, -c2_theta * s_delta],
        [0, -s2_theta * s_delta, c2_theta * s_delta, c_delta]
    ])
    return M

def MuellerLinearPolarizer(theta):
    """
    Returns the Mueller matrix of a linear polarizer with orientation angle theta.
    In terms of degrees !!!!
    """
    theta_rad = np.deg2rad(theta)
    c2_theta = np.cos(2 * theta_rad)
    s2_theta = np.sin(2 * theta_rad)

    M = 0.5 * np.array([
        [1, c2_theta, s2_theta, 0],
        [c2_theta, c2_theta**2, c2_theta * s2_theta, 0],
        [s2_theta, c2_theta * s2_theta, s2_theta**2, 0],
        [0, 0, 0, 0]
    ])
    return M


def pinv_rank4(B):
    """Pseudoinverse von B0 = A W, abgeschnitten auf Rang 4 (Rauschunterdrückung)."""
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    return Vt[:4].T @ np.diag(1/s[:4]) @ U[:, :4].T # Siehe markdown Eintrag

def ecm_calibrate(B, M):
	"""
	B : (K, n, m)  gemessene Matrizen B_k = A M_k W   (k=0 muss 'leer' sein)
	M : (K, 4, 4)  bekannte Mueller-Matrizen der Proben (M[0] = Identität)
	Rückgabe: A (n,4), W (4,m), eps_ECM, Singulärwerte
	"""
	K, n, m = B.shape
	B0PInv = pinv_rank4(B[0])                      # ~ W^+ A^+ -> inverse von (A W)
	# C_k = B0PInv @ B_k  = W^+ A^+ A M_k W = W^+ M_k W
	# -> W C_k = M_k W  <->  M_k W - W C_k = 0 
	# Das Kroneker-Produkt ⊗ wird verwendet, um die Gleichung in eine lineare Form zu bringen, die für alle k gleichzeitig gelöst werden kann
	# Siehe dazu das Markdown Bild unten
	# pro k Vektorisierung: vec(M W - W C) = vec(M W I_m- I_4 W C)
	# = (M ⊗ I_m - I_4 ⊗ CB0^T) vec(W) -> W hat die shape (4,m) -> vec(W) hat die Länge 4*m
	# H W = 0
	H = []
	for k in range(K):
		Ck = B0PInv @ B[k]
		H.append(np.kron(M[k], np.eye(m)) - np.kron(np.eye(4), Ck.T))
	H = np.vstack(H)
	# Gesucht ist H_k vec(X) = 0, mit rauschen ist dies jedoch nun ein minimierungsproblem
	# least squares kann auch über SVD gelöst werden, da die Lösung der kleinste Singulärwert ist
	# Kleinster Singulärwert <-> Eigenvektor von K = H^T H zum kleinsten Eigenwert
	# Die SVD von H = U S V^T -> K = V S U^T U S V^T = V S^2 V^T | V, U orthogonal, S diagonal
	# kleinster eintrag von S^2 ist der kleinste Eigenwert von K, der zugehörige Eigenvektor ist die letzte Spalte von V / Zeile von V^T
	# also reicht es nur die SVD von H zu berechnen und den letzten Eintrag von V^T zu nehmen
	U, s, Vt = np.linalg.svd(H, full_matrices=False)
	# kleinster singulärwert ist der letze diagonaleintrag von s, der zugehörige Eigenvektor ist die letzte Zeile von Vt
	W = Vt[-1].reshape(4, m)

	# Die Skalierung ist hier egal, da aus W -> aW folgt, A -> A/a => B = A/a M aW = A M W
	W = W / W[0].mean()

	# J(A) (- Abweichung vom Messwert) minimieren über alle Proben: B_k ≈ A (M_k W)
	# J(A)  = sum_k || B_k - A (M_k W) ||_F^2 Soll minimiert werden
	#       = sum_k ((B_k - A (M_k W))^T (B_k - A (M_k W)))   
	#   ... = const. + tr(sum_k A (M_k W) (M_k W)^T A^T) - 2 tr(A sum_k B_k (M_k W)^T)   
	#   ... = const. + tr(      A          C1      A^T) - 2 tr(A        C2         )  
	# Ableitung nach A: A C1 A^T    
	# 2 A C1 - 2 C2^T != 0
	# A C1 = C2^T <=> A = C2^T C1^-1 
	C1 = sum((M[k] @ W) @ (M[k] @ W).T for k in range(K))
	C2 = sum(B[k] @ (M[k] @ W).T for k in range(K))
	A = C2 @ np.linalg.inv(C1)

	eps_ecm = s[-1] / s[-2]                     # verhältnis der kleinsten Singulärwerte, sollte sehr klein sein, s[-1] -> 0
	return A, W, eps_ecm, s

def reconstMueller(A:np.ndarray, Res:np.ndarray, W:np.ndarray):
	"""
	Args:
		A : Generator 
		Res : Ergebisse
		W : Analysator

	Returns:
		np.ndarray: Rekonstruierte Muellermatritzen
	"""
	Designmatrix = np.kron(A, W.T)   
	Inverse = np.linalg.pinv(Designmatrix)
	reconst = Res @ Inverse.T
	return reconst.reshape(-1, 4, 4)

def LuChipman(M, eps=1e-12):
    """
    M: (N,4,4) Mueller-Matrizen
    Rückgabe (alle Winkel in rad, shape (N,)):
      diattenuation, depolarization, linear_ret, circular_ret, orientation
    Zerlegung: M = M_Delta @ M_R @ M_D
    """
    M = np.asarray(M, dtype=float)
    M = M / M[:, :1, :1]                      # Normierung auf M00 = 1

    # ---- 1) Diattenuator M_D -------------------------------------------
    Dvec = M[:, 0, 1:]                        # (N,3)
    D = np.linalg.norm(Dvec, axis=1)          # Diattenuation
    D = np.minimum(D, 1 - eps)                # D=1 wäre singulär
    Dhat = Dvec / np.maximum(np.linalg.norm(Dvec, axis=1), eps)[:, None]
    Dvec = Dhat * D[:, None]

    sq = np.sqrt(1 - D**2)
    I3 = np.eye(3)
    mD = sq[:, None, None] * I3 + (1 - sq)[:, None, None] * (Dhat[:, :, None] * Dhat[:, None, :])

    MD = np.zeros_like(M)
    MD[:, 0, 0] = 1
    MD[:, 0, 1:] = Dvec
    MD[:, 1:, 0] = Dvec
    MD[:, 1:, 1:] = mD

    # ---- 2) M' = M_Delta @ M_R = M @ M_D^-1 ----------------------------
    Mp = M @ np.linalg.inv(MD)
    mp = Mp[:, 1:, 1:]                        # (N,3,3)

    # ---- 3) Depolarisator m_Delta über Eigenwerte von m' m'^T ----------
    A = mp @ mp.transpose(0, 2, 1)
    lam = np.clip(np.linalg.eigvalsh(A), 0, None)   # (N,3)
    s = np.sqrt(lam)
    s1 = s.sum(1)
    s2 = s[:, 0]*s[:, 1] + s[:, 1]*s[:, 2] + s[:, 2]*s[:, 0]
    s3 = s.prod(1)                            # = |det m'|
    sign = np.where(np.linalg.det(mp) < 0, -1.0, 1.0)

    lhs = A + s2[:, None, None] * I3
    rhs = s1[:, None, None] * A + s3[:, None, None] * I3
    mDelta = sign[:, None, None] * np.linalg.solve(lhs, rhs)

    depol = 1 - np.abs(np.trace(mDelta, axis1=1, axis2=2)) / 3

    # ---- 4) Retarder m_R = m_Delta^-1 @ m' -----------------------------
    mR = np.linalg.solve(mDelta, mp)

    tr = np.trace(mR, axis1=1, axis2=2)
    R = np.arccos(np.clip((tr - 1) / 2, -1, 1))     # Gesamtretardance
    sinR = np.sin(R)
    f = np.where(sinR > 1e-9, R / (2 * np.where(sinR > 1e-9, sinR, 1)), 0.5)

    a1 = f * (mR[:, 1, 2] - mR[:, 2, 1])      # Q-Komponente
    a2 = f * (mR[:, 2, 0] - mR[:, 0, 2])      # U-Komponente
    a3 = f * (mR[:, 0, 1] - mR[:, 1, 0])      # V-Komponente

    lin_ret = np.hypot(a1, a2)
    circ_ret = a3
    orientation = 0.5 * np.arctan2(a2, a1)    # schnelle Achse, in (-π/2, π/2]

    return D, depol, lin_ret, circ_ret, orientation

def lin_ret_orientation_fast(M, eps=1e-12):
    m = M[:, 1:, 1:] / M[:, :1, :1]
    v1 = m[:, 1, 2] - m[:, 2, 1]
    v2 = m[:, 2, 0] - m[:, 0, 2]
    v3 = m[:, 0, 1] - m[:, 1, 0]
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]

    vn = np.sqrt(v1*v1 + v2*v2 + v3*v3)
    rho = np.hypot(tr, vn)
    R = np.arctan2(vn, tr) + np.arcsin(np.clip(vn / (2*np.maximum(rho, eps)), -1, 1))
    R = np.minimum(R, np.pi)

    lin = R * np.hypot(v1, v2) / np.maximum(vn, eps)
    theta = 0.5 * np.arctan2(v2, v1)
    return lin, theta



def lu_chipman_svd(M, eps=1e-12):
    """
    M: (N,4,4) Mueller-Matrizen
    Rückgabe (Winkel in rad, je shape (N,)):
      diattenuation, depolarization, linear_ret, circular_ret, orientation
    Zerlegung: M = M_Delta @ M_R @ M_D
    """
    M = np.asarray(M, dtype=float)
    N = M.shape[0]
    M = M / M[:, :1, :1]
    I3 = np.eye(3)

    # ---- 1) Diattenuator -------------------------------------------------
    Dvec = M[:, 0, 1:]
    Dn = np.linalg.norm(Dvec, axis=1)
    D = np.minimum(Dn, 1 - eps)
    Dhat = Dvec / np.maximum(Dn, eps)[:, None]
    Dvec = Dhat * D[:, None]

    sq = np.sqrt(1 - D**2)
    mD = (sq[:, None, None] * I3
          + (1 - sq)[:, None, None] * (Dhat[:, :, None] * Dhat[:, None, :]))
    MD = np.zeros_like(M)
    MD[:, 0, 0] = 1
    MD[:, 0, 1:] = Dvec
    MD[:, 1:, 0] = Dvec
    MD[:, 1:, 1:] = mD

    # ---- 2) Diattenuation herausrechnen: M' = M @ M_D^-1 ------------------
    mp = (M @ np.linalg.inv(MD))[:, 1:, 1:]

    # ---- 3) SVD: m' = U diag(S) Vt  ---------------------------------------
    U, S, Vt = np.linalg.svd(mp)
    Q = U @ Vt                                   # orthogonal, det = ±1
    s = np.where(np.linalg.det(Q) < 0, -1.0, 1.0)

    depol = 1 - S.sum(axis=1) / 3                # Δ = 1 - |tr(mΔ)|/3
    mR = s[:, None, None] * Q                    # Rotation, det = +1

    # ---- 4) Retardance-Vektor aus mR --------------------------------------
    v = np.stack([mR[:, 1, 2] - mR[:, 2, 1],
                  mR[:, 2, 0] - mR[:, 0, 2],
                  mR[:, 0, 1] - mR[:, 1, 0]], axis=1)          # = 2 sin(R) * n
    vn = np.linalg.norm(v, axis=1)
    cosR = (np.trace(mR, axis1=1, axis2=2) - 1) / 2
    R = np.arctan2(vn / 2, cosR)                 # stabiler als arccos

    # Achse: normal aus v, nahe R = π aus dem symmetrischen Anteil
    n = v / np.maximum(vn, eps)[:, None]

    near_pi = (vn < 1e-3) & (cosR < 0)
    if near_pi.any():
        idx = np.nonzero(near_pi)[0]
        Ssym = 0.5 * (mR[idx] + mR[idx].transpose(0, 2, 1))
        B = (Ssym - cosR[idx, None, None] * I3) / (1 - cosR[idx])[:, None, None]
        k = np.argmax(np.einsum('nii->ni', B), axis=1)
        col = B[np.arange(len(idx)), :, k]
        col /= np.maximum(np.linalg.norm(col, axis=1), eps)[:, None]
        sg = np.sign(np.einsum('ni,ni->n', col, v[idx]))
        sg[sg == 0] = 1.0
        n[idx] = col * sg[:, None]

    a = R[:, None] * n                           # Retardance-Vektor
    lin_ret = np.hypot(a[:, 0], a[:, 1])
    circ_ret = a[:, 2]
    orientation = 0.5 * np.arctan2(a[:, 1], a[:, 0])

    return D, depol, lin_ret, circ_ret, orientation


def differential_decomposition(M: np.ndarray):
    """
    M : (N, 4, 4) (oder (:, 4, 4)) Mueller-Matrizen.

    Rueckgabe (jeweils Shape (N,)):
      Elementare Eigenschaften (Lm):
        LB, LBp        lineare Doppelbrechung 0/90 deg bzw. +-45 deg   [rad]
      Abgeleitet:
        retardance     lineare Retardierung delta = hypot(LB, LBp) = sqrt(LB^2 + LBp^2)    [rad], >= 0
        orientation    Orientierung der schnellen Achse theta = 0.5*atan2(LBp, LB),
    """
    M = np.asarray(M, dtype=float)
    if M.shape[-2:] != (4, 4):
        raise ValueError(f"Erwarte (0, 4, 4), erhalten {M.shape}")

    Mn = M / M[:, 0:1, 0:1]                       # Transmission herausnormieren
    L = batched_logm(Mn)
    G = np.eye(4) * np.array([1,-1,-1,-1])
    Lm = 0.5 * (L - G @ np.swapaxes(L, -1, -2) @ G)
    LB = Lm[:, 2, 3]
    LBp = Lm[:, 3, 1]

    return np.hypot(LB, LBp), 0.5 * np.arctan2(LBp, LB)



def createArchitecture(name):
	Architektur = ["calibration/Lcrs/LCR1", "calibration/Lcrs/LCR2", "calibration/Lcrs/LCR3", "calibration/Lcrs/LCR4",
				"calibration/EV/Probe1", "calibration/EV/Probe2", "calibration/EV/Probe3", "calibration/EV/Probe4",  
				"raw/"
				]
	for ordner in Architektur:
		os.makedirs(f"./auswertung/{name}/mueller/{ordner}", exist_ok=True)
	return None


class Datensatz:
	__rawData = []
	__DataNames = []
	__greenIntensity = []
	__Volts = []
	__numberOfFiles = 0
	__Architektur = ["calibration/Lcrs/LCR1", "calibration/Lcrs/LCR2", "calibration/Lcrs/LCR3", "calibration/Lcrs/LCR4",
					"calibration/EV/Probe1", "calibration/EV/Probe2", "calibration/EV/Probe3", "calibration/EV/Probe4",  
					"raw/"
					]
	__RunName = "test"
	
	def get_Volts(self):
		return self.__Volts
	def get_GreenIntensities(self):
		return self.__greenIntensity
	def get_rawData(self):
		return self.__rawData
	def get_DataNames(self):
		return self.__DataNames
	def get_NumFiles(self):
		return self.__numberOfFiles
	def get_RunName(self):
			return self.__RunName

	def getFilesOfType(self, pathStr:str, Type:str=".csv"):
		DateienOfType = [
			datei for datei in os.listdir(f"./auswertung/{self.__RunName}/mueller/{pathStr}")
			if datei.lower().endswith(".csv")
		]
		return DateienOfType
	
	def __init__(self, RunName:str = None, numerOfRetarders:int = 4, Type:str = None):
		self.__rawData = []
		self.__DataNames = []
		self.__greenIntensity = []
		self.__Volts = []
		self.__numberOfFiles = 0
		self.__RunName = "test"
		if RunName != None:
			self.__RunName = RunName
			for index in range(numerOfRetarders):
				temp = self.getFilesOfType(self.__Architektur[index], Type)
				if len(temp) == 1:
					path = f"./auswertung/{self.__RunName}/mueller/{self.__Architektur[index]}/{temp[0]}"
				else:
					print(f"There are {len(temp)} csv Files within directory ./auswertung/{self.__RunName}/mueller/{self.__Architektur[index]}, please only supply a singular file for nonabiguity")
				self.__numberOfFiles += 1
				temp = np.loadtxt(path, delimiter=",", dtype=str)
				self.__rawData.append(np.array(temp[1:, :], dtype=float))
				self.__DataNames.append(np.array(temp[0, :]))
				self.__greenIntensity.append(self.__rawData[-1][:,6])
				self.__Volts.append(self.__rawData[-1][:,1])
		return print(index, " files have beein loaded")

	def addFile(self, path:str):
		temp = np.loadtxt(path, delimiter=",", dtype=str)
		self.__numberOfFiles += 1
		self.__rawData.append(np.array(temp[1:, :], dtype=float))
		self.__DataNames.append(np.array(temp[0, :]))
		self.__greenIntensity.append(self.__rawData[-1][:,6])
		self.__Volts.append(self.__rawData[-1][:,1])
		return

	def createArchitecture(self, name = None):
		if name != None:
			self.__RunName = name
		for ordner in self.__Architektur:
			os.makedirs(f"./auswertung/{self.__RunName}/mueller/{ordner}", exist_ok=True)
		return None

	def fitLCR(self, numberOfRetarder = 4, y_err = 1, xLabel = "Volts [V]", yLabel = "Intensity"):
		def intens(x, Intensity=3000, a=0.6, b=10.4, c=1.0, d=6.3, e=0.28):
			return 1/4 * (Intensity-Intensity*np.cos(a + b /(1+(x/c)**d)**e)) #e*x

		# a   0.59509836	
		# b	10.6031789	
		# c	0.95045233	
		# d	6.35931250	
		# e	0.28353384	
		mod = Model(intens)
		pars = mod.make_params()
		pars["a"].min = 0.00001
		pars["b"].min = 8
		pars["c"].min = 0.5
		pars["d"].min = 4
		pars["e"].min = 0.00001
		pars["a"].max = 1
		pars["b"].max = 12
		pars["c"].max = 2
		pars["d"].max = 10
		pars["e"].max = 1

		for Index in range(numberOfRetarder):
			result = mod.fit(self.__greenIntensity[Index], pars, x=self.__Volts[Index])
			dynamic_resolution_array = np.arange(min(self.__Volts[Index]),max(self.__Volts[Index]), 0.001*abs(max(self.__Volts[Index])-min(self.__Volts[Index])))
			fig = plt.figure(figsize=(9,6), dpi=80)
			plt.plot(dynamic_resolution_array, result.eval(x = dynamic_resolution_array), 'r-', label = r'Fit: reduced $\chi^2$ =  ' + f"{result.result.redchi:.3}")
			plt.errorbar(
				y = self.__greenIntensity[Index], 
				x = self.__Volts[Index], 
				yerr = y_err,
				fmt = 'o', markersize = 3.5, alpha = 1, mfc = 'black', c = 'skyblue', zorder = 0, label = r'Werte'
				) #xerr = x_err, yerr = y_err, 
			plt.legend(loc='best')
	
			plt.ylabel(yLabel, fontsize=20)
			plt.xlabel(xLabel, fontsize=20)
	
			plt.legend(fontsize=12)
			plt.xticks(fontsize=16)
			plt.yticks(fontsize=16)
			plt.tight_layout()
			fig.savefig(f"./auswertung/{self.__RunName}/mueller/{self.__Architektur[Index]}/LCR{Index}_Fit.pdf")
			# plt.show()
			save_modelresult(result, f"./auswertung/{self.__RunName}/mueller/{self.__Architektur[Index]}/LCR{Index}_FitResult.sav")

	
	def getVoltageMap(self, Retardences:np.ndarray ,NumberOfRetarders:int = 4):
		# def ret(x, a=1.1, b=8.4, c=1.28, d=4.3, e=0.45):
		# 	return a + b /(1+(x/c)**d)**e
		def retInv(x, a=0.6, b=10, c=1, d=6.4, e=0.3):
			return c * np.power((np.power(b/(x-a), 1/e)-1), 1/d)
		Voltage_lst = []
		for Index in range(NumberOfRetarders):
			result = load_modelresult(f"./auswertung/{self.__RunName}/mueller/{self.__Architektur[Index]}/LCR{Index}_FitResult.sav")
			Keys = [key for key in result.params]
			Voltages = retInv(Retardences, result.params[Keys[1]].value, result.params[Keys[2]].value, result.params[Keys[3]].value, result.params[Keys[4]].value, result.params[Keys[5]].value)
			Voltage_lst.append(Voltages)
			with open(f"./auswertung/{self.__RunName}/mueller/{self.__Architektur[Index]}/LCR{Index}_VoltageList.npy", 'wb') as f:
				np.save(f, Voltages)
			#imwrite(f"./auswertung/{self.__RunName}/mueller/{self.__Architektur[Index]}/LCR{Index}_VoltageList.tif", Voltages)
		print(Voltage_lst)
		return Voltage_lst

	def loadForEcmCal(self, numerOfRetarders:int = 4, Type:str = None, offset = 4):
		self.__rawData = []
		self.__DataNames = []
		self.__greenIntensity = []
		self.__Volts = []

		for index in range(numerOfRetarders):
			temp = self.getFilesOfType(self.__Architektur[index + offset], Type)
			if len(temp) == 1:
				path = f"./auswertung/{self.__RunName}/mueller/{self.__Architektur[index + offset]}/{temp[0]}"
			else:
				print(f"There are {len(temp)} csv Files within directory ./auswertung/{self.__RunName}/mueller/{self.__Architektur[index + offset]}, please only supply a singular file for nonabiguity")
			temp = np.loadtxt(path, delimiter=",", dtype=str)
			self.__rawData.append(np.array(temp[1:, :], dtype=float))
			self.__DataNames.append(np.array(temp[0, :]))
			self.__greenIntensity.append(self.__rawData[-1][:,6])
			self.__Volts.append(self.__rawData[-1][:,1])
		return print(index , " files have beein loaded")
	
	def ecm_calibrate(self, M=None):
		"""
		B : (K, n, m)  gemessene Matrizen B_k = A M_k W   (k=0 muss 'leer' sein)
		M : (K, 4, 4)  bekannte Mueller-Matrizen der Proben (M[0] = Identität)
		Rückgabe: A (n,4), W (4,m), eps_ECM, Singulärwerte
		"""
		if np.all(M == None):
			M = np.array([np.eye(4), MuellerLinearPolarizer(0), MuellerLinearPolarizer(45), MuellerRetarder(90,0)])
		self.loadForEcmCal()
		B = np.array(self.__greenIntensity).reshape(-1,6,6)
		

		K, n, m = B.shape
		B0PInv = pinv_rank4(B[0])                      # ~ W^+ A^+ -> inverse von (A W)
		# C_k = B0PInv @ B_k  = W^+ A^+ A M_k W = W^+ M_k W
		# -> W C_k = M_k W  <->  M_k W - W C_k = 0 
		# Das Kroneker-Produkt ⊗ wird verwendet, um die Gleichung in eine lineare Form zu bringen, die für alle k gleichzeitig gelöst werden kann
		# Siehe dazu das Markdown Bild unten
		# pro k Vektorisierung: vec(M W - W C) = vec(M W I_m- I_4 W C)
		# = (M ⊗ I_m - I_4 ⊗ CB0^T) vec(W) -> W hat die shape (4,m) -> vec(W) hat die Länge 4*m
		# H W = 0
		H = []
		for k in range(K):
			Ck = B0PInv @ B[k]
			H.append(np.kron(M[k], np.eye(m)) - np.kron(np.eye(4), Ck.T))
		H = np.vstack(H)
		# Gesucht ist H_k vec(X) = 0, mit rauschen ist dies jedoch nun ein minimierungsproblem
		# least squares kann auch über SVD gelöst werden, da die Lösung der kleinste Singulärwert ist
		# Kleinster Singulärwert <-> Eigenvektor von K = H^T H zum kleinsten Eigenwert
		# Die SVD von H = U S V^T -> K = V S U^T U S V^T = V S^2 V^T | V, U orthogonal, S diagonal
		# kleinster eintrag von S^2 ist der kleinste Eigenwert von K, der zugehörige Eigenvektor ist die letzte Spalte von V / Zeile von V^T
		# also reicht es nur die SVD von H zu berechnen und den letzten Eintrag von V^T zu nehmen
		U, s, Vt = np.linalg.svd(H, full_matrices=False)
		# kleinster singulärwert ist der letze diagonaleintrag von s, der zugehörige Eigenvektor ist die letzte Zeile von Vt
		W = Vt[-1].reshape(4, m)

		# Die Skalierung ist hier egal, da aus W -> aW folgt, A -> A/a => B = A/a M aW = A M W
		W = W / W[0].mean()

		# J(A) (- Abweichung vom Messwert) minimieren über alle Proben: B_k ≈ A (M_k W)
		# J(A)  = sum_k || B_k - A (M_k W) ||_F^2 Soll minimiert werden
		#       = sum_k ((B_k - A (M_k W))^T (B_k - A (M_k W)))   
		#   ... = const. + tr(sum_k A (M_k W) (M_k W)^T A^T) - 2 tr(A sum_k B_k (M_k W)^T)   
		#   ... = const. + tr(      A          C1      A^T) - 2 tr(A        C2         )  
		# Ableitung nach A: A C1 A^T    
		# 2 A C1 - 2 C2^T != 0
		# A C1 = C2^T <=> A = C2^T C1^-1 
		C1 = sum((M[k] @ W) @ (M[k] @ W).T for k in range(K))
		C2 = sum(B[k] @ (M[k] @ W).T for k in range(K))
		A = C2 @ np.linalg.inv(C1)

		# eps_ecm = s[-1] / s[-2]                     # verhältnis der kleinsten Singulärwerte, sollte sehr klein sein, s[-1] -> 0
		with open(f'./auswertung/{self.__RunName}/mueller/CalibratedAW.npy', 'wb') as f:
			np.save(f, A)
			np.save(f, W)
		# with open(f'test.npy', 'rb') as f:
		# 	A = np.load(f)
		# 	W = np.load(f)
		return A, W # , eps_ecm, s



# def batched_logm(M: np.ndarray, eps: float = 1e-8) -> np.ndarray:
#     """Matrixlogarithmus fuer (:, 4, 4) ueber Eigenzerlegung (vektorisiert)."""
#     lam, V = np.linalg.eig(M)
#     # rauschbedingte reelle, nicht-positive Eigenwerte abfangen (sonst log -> i*pi)
#     bad = (np.abs(lam.imag) < 1e-12) & (lam.real < eps)
#     lam = np.where(bad, eps + 0j, lam)
#     L = (V * np.log(lam)[:, None, :]) @ np.linalg.inv(V)
#     return L.real


# def differentialDecompositionFull(M: np.ndarray):
#     """
#     M : (N, 4, 4) (oder (:, 4, 4)) Mueller-Matrizen.

#     Rueckgabe (jeweils Shape (N,)):
#       Elementare Eigenschaften (Lm):
#         LB, LBp        lineare Doppelbrechung 0/90 deg bzw. +-45 deg   [rad]
#       Abgeleitet:
#         retardance     lineare Retardierung delta = hypot(LB, LBp) = sqrt(LB^2 + LBp^2)    [rad], >= 0
#         orientation    Orientierung der schnellen Achse theta = 0.5*atan2(LBp, LB),
# 		diattenuation
# 		angle of diattenuation
#     """
#     M = np.asarray(M, dtype=float)
#     if M.shape[-2:] != (4, 4):
#         raise ValueError(f"Erwarte (0, 4, 4), erhalten {M.shape}")

#     Mn = M / M[:, 0:1, 0:1]                       # Transmission herausnormieren
#     L = batched_logm(Mn)
#     G = np.eye(4) * np.array([1,-1,-1,-1])
#     Lm = 0.5 * (L - G @ np.swapaxes(L, -1, -2) @ G)
#     # Lu = 0.5 * (L + G @ np.swapaxes(L, -1, -2) @ G)
#     LB = Lm[:, 2, 3]
#     LBp = Lm[:, 3, 1]
#     LD = Lm[:,0 ,1 ]
#     LDp = Lm[:,0 ,2 ]
#     return np.hypot(LB, LBp), 0.5 * np.arctan2(LBp, LB), np.hypot(LD, LDp), 0.5 * np.arctan2(LDp, LD)




from scipy.linalg import logm as _scipy_logm
def batched_logm(M: np.ndarray, eps: float = 1e-8, cond_max: float = 1e10) -> np.ndarray:
    """Matrixlogarithmus fuer (N, 4, 4) via Eigenzerlegung (vektorisiert).

    Ungueltige Eintraege (nicht endlich) -> NaN im Ergebnis.
    Schlecht konditionierte Eintraege (fast defekte Matrizen) -> Fallback auf
    scipy.linalg.logm (langsamer, aber robuster); schlaegt dieser fehl -> NaN.
    """
    M = np.asarray(M, dtype=float)
    out = np.full(M.shape, np.nan)

    ok = np.isfinite(M).all(axis=(-2, -1))
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)

    lam, V = np.linalg.eig(M[idx])

    # rauschbedingte reelle, nicht-positive Eigenwerte abfangen (sonst log -> i*pi)
    bad = (np.abs(lam.imag) < 1e-12) & (lam.real < eps)
    lam = np.where(bad, eps + 0j, lam)

    # Konditionierung der Eigenvektormatrix pruefen
    cond = np.linalg.cond(V)
    good = np.isfinite(cond) & (cond < cond_max)

    # Schneller, vektorisierter Pfad nur fuer gut konditionierte Matrizen
    if good.any():
        Vg = V[good]
        Lg = (Vg * np.log(lam[good])[:, None, :]) @ np.linalg.inv(Vg)
        out[idx[good]] = Lg.real

    # Langsamer Fallback fuer die uebrigen
    for i in idx[~good]:
        try:
            out[i] = _scipy_logm(M[i]).real
        except Exception:
            pass  # bleibt NaN

    # Nicht-endliche Ergebnisse sicherheitshalber auf NaN setzen
    out[~np.isfinite(out)] = np.nan
    return out


def differentialDecompositionFull(M: np.ndarray, m00_min: float = 1e-12):
    """
    M : (N, 4, 4) Mueller-Matrizen.

    Rueckgabe (jeweils Shape (N,), NaN fuer ungueltige Eintraege):
      retardance, orientation, diattenuation, angle of diattenuation
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 3 or M.shape[-2:] != (4, 4):
        raise ValueError(f"Erwarte (N, 4, 4), erhalten {M.shape}")

    m00 = M[:, 0, 0]
    valid = np.isfinite(M).all(axis=(-2, -1)) & (np.abs(m00) > m00_min)

    Mn = np.full(M.shape, np.nan)
    Mn[valid] = M[valid] / m00[valid, None, None]   # Transmission herausnormieren

    L = batched_logm(Mn)
    G = np.diag([1.0, -1.0, -1.0, -1.0])
    Lm = 0.5 * (L - G @ np.swapaxes(L, -1, -2) @ G)

    LB, LBp = Lm[:, 2, 3], Lm[:, 3, 1]
    LD, LDp = Lm[:, 0, 1], Lm[:, 0, 2]

    return (np.hypot(LB, LBp), 0.5 * np.arctan2(LBp, LB),
            np.hypot(LD, LDp), 0.5 * np.arctan2(LDp, LD))


def green_channel(raw, pattern="RGGB"):
    raw = raw.astype(np.float32)
    h, w = raw.shape

    # Grün-Maske je nach Muster
    mask = np.zeros((h, w), dtype=bool)
    if pattern in ("RGGB", "BGGR"):      # Grün bei (0,1) und (1,0)
        mask[0::2, 1::2] = True
        mask[1::2, 0::2] = True
    else:                                # GRBG, GBRG: Grün bei (0,0) und (1,1)
        mask[0::2, 0::2] = True
        mask[1::2, 1::2] = True

    kernel = np.array([[0, 1, 0],
                       [1, 0, 1],
                       [0, 1, 0]], dtype=np.float32) / 4.0

    interp = convolve(raw * mask, kernel, mode="mirror")
    return np.where(mask, raw, interp)   # echte Grünwerte bleiben unverändert


def getFilesOfType(pathStr:str, Type:str=".csv"):
    DateienOfType = [
        datei for datei in os.listdir(pathStr)
        if datei.lower().endswith(Type)
    ]
    return DateienOfType


def sortedTiffs(tile_path):
    """Return the .tiff filenames of a folder in a deterministic, natural order (2.tiff before 10.tiff)."""
    files = getFilesOfType(f"{tile_path}", ".tiff")
    return sorted(files, key=lambda f: [int(t) if t.isdigit() else t.lower()
                                        for t in re.split(r"(\d+)", f)])

def load_tileMask(tile_path):
    files = sortedTiffs(tile_path)
    with TiffFile(f"{tile_path}/{files[0]}") as tif:
        m, n = tif.pages[0].asarray().shape
    tileArray = np.zeros((m, n, len(files)))
    for i, file in enumerate(files):
        with TiffFile(f"{tile_path}/{file}") as tif:
            tileArray[:, :, i] = tif.pages[0].asarray()
    return tileArray


def load_tile(tile_path):
    files = sortedTiffs(tile_path)
    with TiffFile(f"{tile_path}/{files[0]}") as tif:
        m, n = tif.pages[0].asarray().shape
    tileArray = np.zeros((m, n, len(files)))
    for i, file in enumerate(files):
        with TiffFile(f"{tile_path}/{file}") as tif:
            tileArray[:, :, i] = green_channel(tif.pages[0].asarray())
    return tileArray


def getMask(path):
    temp = load_tileMask(f"{path}")
    temp = np.array(temp, dtype=np.float32)
    m, n, o = temp.shape # l,m,n,o = temp.shape
    # evens = np.empty((m, int(n/2), o), dtype=temp.dtype)
    # evens[0::2,:] = temp[0::2, 0::2,:]   # gerade Zeilen: Spalten 0, 2, 4, ...
    # evens[1::2,:] = temp[1::2, 1::2,:]   # ungerade Zeilen: Spalten 1, 3, 5, ...
    odds = np.empty((m, int(n/2), o), dtype=temp.dtype)
    odds[0::2,:] = temp[0::2, 1::2,:]  # 01 03 05 ...
    odds[1::2,:] = temp[1::2, 0::2,:]  # 10 12 14 ...
    mask_ = np.zeros_like(odds, dtype=bool)
    for i in range(o):
        sorted_arr = np.sort(odds[:,:,i].ravel())
        threshold_index = int((sorted_arr.shape[0]*0.6))
        mask_[:,:,i] = odds[:,:,i] >= sorted_arr[threshold_index]*1.2
    # Wenn 50% der Masken den Pixel maskiert haben, wird er akzeptiert
    mask_ = np.array(np.sum(mask_, axis=2) > mask_.shape[-1]/2, dtype=np.bool)
    return mask_


def green_to_full(odds, fill_value=0):
    """
    odds: (m, n/2, o) -> full: (m, n, o)
    Grüne Pixel (Muster: gerade Zeilen -> ungerade Spalten,
                 ungerade Zeilen -> gerade Spalten), Rest = fill_value.
    """
    m, n_half, o = odds.shape
    full = np.full((m, 2 * n_half, o), fill_value, dtype=odds.dtype)
    full[0::2, 1::2, :] = odds[0::2, :, :]   # 01 03 05 ...
    full[1::2, 0::2, :] = odds[1::2, :, :]   # 10 12 14 ...
    return full