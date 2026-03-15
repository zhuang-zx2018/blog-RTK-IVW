########################################################################
# Author(s):    Shubh Gupta
# Date:         21 September 2021
# Desc:         Coordinate conversion calculations
#               Code borrows from https://github.com/commaai/laika 
########################################################################
import numpy as np

# Coordinate conversions (From https://github.com/commaai/laika)
a = 6378137
b = 6356752.3142
esq = 6.69437999014 * 0.001
e1sq = 6.73949674228 * 0.001


def geodetic2ecef(geodetic, radians=False):
    geodetic = np.array(geodetic)
    input_shape = geodetic.shape
    geodetic = np.atleast_2d(geodetic)

    ratio = 1.0 if radians else (np.pi / 180.0)
    lat = ratio * geodetic[:, 0]
    lon = ratio * geodetic[:, 1]
    alt = geodetic[:, 2]

    xi = np.sqrt(1 - esq * np.sin(lat) ** 2)
    x = (a / xi + alt) * np.cos(lat) * np.cos(lon)
    y = (a / xi + alt) * np.cos(lat) * np.sin(lon)
    z = (a / xi * (1 - esq) + alt) * np.sin(lat)
    ecef = np.array([x, y, z]).T
    return ecef.reshape(input_shape)


def ecef2geodetic(ecef, radians=False):
    """
    Convert ECEF coordinates to geodetic using ferrari's method
    """
    # Save shape and export column
    ecef = np.atleast_1d(ecef)
    input_shape = ecef.shape
    ecef = np.atleast_2d(ecef)
    x, y, z = ecef[:, 0], ecef[:, 1], ecef[:, 2]

    ratio = 1.0 if radians else (180.0 / np.pi)

    # Conver from ECEF to geodetic using Ferrari's methods
    # https://en.wikipedia.org/wiki/Geographic_coordinate_conversion#Ferrari.27s_solution
    r = np.sqrt(x * x + y * y)
    Esq = a * a - b * b
    F = 54 * b * b * z * z
    G = r * r + (1 - esq) * z * z - esq * Esq
    C = (esq * esq * F * r * r) / (pow(G, 3))
    S = np.cbrt(1 + C + np.sqrt(C * C + 2 * C))
    P = F / (3 * pow((S + 1 / S + 1), 2) * G * G)
    Q = np.sqrt(1 + 2 * esq * esq * P)
    r_0 = -(P * esq * r) / (1 + Q) + np.sqrt(0.5 * a * a * (1 + 1.0 / Q) - \
                                             P * (1 - esq) * z * z / (Q * (1 + Q)) - 0.5 * P * r * r)
    U = np.sqrt(pow((r - esq * r_0), 2) + z * z)
    V = np.sqrt(pow((r - esq * r_0), 2) + (1 - esq) * z * z)
    Z_0 = b * b * z / (a * V)
    h = U * (1 - b * b / (a * V))
    lat = ratio * np.arctan((z + e1sq * Z_0) / r)
    lon = ratio * np.arctan2(y, x)

    # stack the new columns and return to the original shape
    geodetic = np.column_stack((lat, lon, h))
    return geodetic.reshape(input_shape)


def ecef2geodetic_robust(ecef, radians=False):
    """
    Convert ECEF coordinates to geodetic using Ferrari's method.
    Optimized for RL Stability: Handles NaNs, Infs, and Exploding Gradients safely.
    """
    # -------------------------------------------------------------------------
    # 1. WGS84 Ellipsoid Constants (Embedded for standalone usage)
    # -------------------------------------------------------------------------
    a = 6378137.0
    b = 6356752.3142
    # esq = 1 - (b/a)^2
    esq = 6.69437999014e-3
    # e1sq = (a/b)^2 - 1
    e1sq = 6.73949674228e-3

    # -------------------------------------------------------------------------
    # 2. Input Handling & Shape Preservation
    # -------------------------------------------------------------------------
    ecef = np.array(ecef, dtype=float)
    original_shape = ecef.shape

    # Ensure 2D array: (N, 3)
    if ecef.ndim == 1:
        ecef = ecef.reshape(1, -1)

    x, y, z = ecef[:, 0], ecef[:, 1], ecef[:, 2]

    # -------------------------------------------------------------------------
    # 3. Numerical Safety System (The Core Improvement)
    # -------------------------------------------------------------------------
    # Initialize outputs with safe defaults (0 lat, 0 lon, 1e6 height)
    lat = np.zeros_like(x)
    lon = np.zeros_like(x)
    h = np.full_like(x, 1e6)

    # [Check 1] NaN / Inf check
    is_valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    # [Check 2] Range check (Anti-Explosion)
    # If coordinate > 100,000 km (1e8 m), it's definitely an RL divergence.
    # Ferrari's method involves G^3, if input is 1e8, G~1e16, G^3~1e48 (Safe)
    # But if input is 1e20, G~1e40, G^3~1e120 (Overflow risk starts here)
    # We set a generous limit: 1e9 meters (approx distance to Moon)
    r_sq = x * x + y * y + z * z
    is_within_range = r_sq < (1e9 ** 2)

    # Only process "Good" indices
    process_mask = is_valid & is_within_range

    # If no data is good, return defaults immediately
    if not np.any(process_mask):
        print("[ecef2geodetic_robust] All inputs are NaN or Inf. Returning default values.")
        return np.column_stack((lat, lon, h)).reshape(original_shape)

    # Extract clean data for calculation
    gx, gy, gz = x[process_mask], y[process_mask], z[process_mask]

    # -------------------------------------------------------------------------
    # 4. Ferrari's Solution (Vectorized on masked data)
    # -------------------------------------------------------------------------
    r = np.sqrt(gx * gx + gy * gy)
    Esq = a * a - b * b
    F = 54 * b * b * gz * gz
    G = r * r + (1 - esq) * gz * gz - esq * Esq

    # Protect against division by zero (unlikely but safe to have)
    G = np.maximum(G, 1e-6)

    C = (esq * esq * F * r * r) / (G * G * G)
    S = np.cbrt(1 + C + np.sqrt(C * C + 2 * C))

    # Denominator protection
    denom_P = 3 * ((S + 1 / S + 1) ** 2) * G * G
    denom_P = np.maximum(denom_P, 1e-6)

    P = F / denom_P
    Q = np.sqrt(1 + 2 * esq * esq * P)

    r_0_term1 = -(P * esq * r) / (1 + Q)
    # Safe Sqrt for r_0
    inner_sqrt = 0.5 * a * a * (1 + 1.0 / Q) - \
                 P * (1 - esq) * gz * gz / (Q * (1 + Q)) - 0.5 * P * r * r
    r_0 = r_0_term1 + np.sqrt(np.maximum(0, inner_sqrt))

    U = np.sqrt((r - esq * r_0) ** 2 + gz * gz)
    V = np.sqrt((r - esq * r_0) ** 2 + (1 - esq) * gz * gz)
    Z_0 = b * b * gz / (a * V)

    gh = U * (1 - b * b / (a * V))
    glat = np.arctan((gz + e1sq * Z_0) / r)
    glon = np.arctan2(gy, gx)

    # -------------------------------------------------------------------------
    # 5. Result Assembly
    # -------------------------------------------------------------------------
    if not radians:
        deg_rad = 180.0 / np.pi
        glat *= deg_rad
        glon *= deg_rad

    # Fill back the calculated values into the safe containers
    lat[process_mask] = glat
    lon[process_mask] = glon
    h[process_mask] = gh

    # Restore original shape
    return np.column_stack((lat, lon, h)).reshape(original_shape)


class LocalCoord(object):
    """
     Allows conversions to local frames. In this case NED.
     That is: North East Down from the start position in
     meters.
    """

    def __init__(self, init_geodetic, init_ecef):
        self.init_ecef = init_ecef
        lat, lon, _ = (np.pi / 180) * np.array(init_geodetic)
        self.ned2ecef_matrix = np.array([[-np.sin(lat) * np.cos(lon), -np.sin(lon), -np.cos(lat) * np.cos(lon)],
                                         [-np.sin(lat) * np.sin(lon), np.cos(lon), -np.cos(lat) * np.sin(lon)],
                                         [np.cos(lat), 0, -np.sin(lat)]])
        self.ecef2ned_matrix = self.ned2ecef_matrix.T

    @classmethod
    def from_geodetic(cls, init_geodetic):
        init_ecef = geodetic2ecef(init_geodetic)
        return LocalCoord(init_geodetic, init_ecef)

    @classmethod
    def from_ecef(cls, init_ecef):
        init_geodetic = ecef2geodetic(init_ecef)
        return LocalCoord(init_geodetic, init_ecef)

    def ecef2ned(self, ecef):
        ecef = np.array(ecef)
        # Convert to column vectors for calculation before returning in the same shape as the input
        input_shape = ecef.shape
        if input_shape[0] == 3:
            return_vect = np.matmul(self.ecef2ned_matrix,
                                    (np.reshape(ecef, [3, -1]) - np.reshape(self.init_ecef, [3, -1])))
        elif input_shape[1] == 3:
            return_vect = np.matmul(self.ecef2ned_matrix,
                                    (np.reshape(ecef.T, [3, -1]) - np.reshape(self.init_ecef, [3, -1])))
        return np.reshape(return_vect, input_shape)

    def ecef2nedv(self, ecef):
        ecef = np.array(ecef)
        # Convert to column vectors for calculation before returning in the same shape as the input
        input_shape = ecef.shape
        if input_shape[0] == 3:
            return_vect = np.matmul(self.ecef2ned_matrix, ecef)
        elif input_shape[1] == 3:
            return_vect = np.matmul(self.ecef2ned_matrix, ecef.T)
        return np.reshape(return_vect, input_shape)

    def ned2ecef(self, ned):
        ned = np.array(ned)
        # Convert to column vectors for calculation before returning in the same shape as the input
        input_shape = ned.shape
        if input_shape[0] == 3:
            return_vect = np.matmul(self.ned2ecef_matrix, ned) + np.reshape(self.init_ecef, [3, -1])
            return return_vect
        elif input_shape[1] == 3:
            return_vect = np.matmul(self.ned2ecef_matrix, ned.T) + np.reshape(self.init_ecef, [3, -1])
            return return_vect.T
        # return np.reshape(return_vect, input_shape)

    def ned2ecefv(self, ned):
        ned = np.array(ned)
        # Convert to column vectors for calculation before returning in the same shape as the input
        input_shape = ned.shape
        if input_shape[0] == 3:
            return_vect = np.matmul(self.ned2ecef_matrix, ned)
            return return_vect
        elif input_shape[1] == 3:
            return_vect = np.matmul(self.ned2ecef_matrix, ned.T)
            return return_vect.T
        # return np.reshape(return_vect, input_shape)

    def geodetic2ned(self, geodetic):
        ecef = geodetic2ecef(geodetic)
        return self.ecef2ned(ecef)

    def ned2geodetic(self, ned):
        ecef = self.ned2ecef(ned)
        return ecef2geodetic(ecef)
