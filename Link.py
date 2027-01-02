import numpy as np
import sympy as sp
from .InertiaSet import InertiaSet
from .SpatialAlgebra import Origin, Translation, Rotation

class Link:
    def __init__(self, name, lid):
        self.name = name        # name
        self.lid = lid          # temporary ID (replaced by standard DFS parse ordering)
        self.urdf_lid = lid     # URDF ordered ID
        self.bfs_lid = lid      # temporary ID (replaced by BFS parse ordering)
        self.bfs_level = 0      # temporary level (replaced by BFS parse ordering)
        self.parent_id = None   # temporary ID (replaced later)
        self.origin = Origin()  # Fixed origin location
        self.mass = None
        self.inertia = None
        self.spatial_ineratia = None
        # True for intentionally-massless links (the world base frame, or a
        # decomposition dummy link). Distinguishes a legitimate zero-inertia
        # link from a degenerate <inertial> on a real moving body, which strict
        # parse mode must reject. See is_world_base_frame (the heuristic trap:
        # ANY mass==0 link reads as the world base unless flagged otherwise).
        self.is_dummy = False

    def set_id(self, id_in):
        self.lid = id_in

    def set_parent_id(self, id_in):
        self.parent_id = id_in    

    def set_bfs_id(self, id_in):
        self.bfs_id = id_in

    def set_bfs_level(self, level_in):
        self.bfs_level = level_in

    def set_subtree(self, subtree_in):
        self.subtree = subtree_in

    def set_origin_xyz(self, x, y = None, z = None):
        self.origin.set_translation(x,y,z)

    def set_origin_rpy(self, r, p = None, y = None):
        self.origin.set_rotation(r,p,y)

    def set_inertia(self, mass, ixx, ixy, ixz, iyy, iyz, izz):
        self.mass = mass
        self.inertia = InertiaSet(ixx,ixy,ixz,iyy,iyz,izz)
        self.build_spatial_inertia()

    def set_spatial_inertia(self, inertia_in):
        self.spatial_ineratia = inertia_in

    def build_spatial_inertia(self):
        if self.inertia is None or self.origin.translation is None:
            print("[!Error] Set origin and inertia first!")
        # I6x6 = I3x3 + mccT   mc    I3x3 = Ixx   Ixy   Ixz    c =   0 -cz  cy
        #         mcT          mI           Ixy   Iyy   Iyz         cz   0 -cx
        #                                   Ixz   Iyz   Izz        -cy  cx  0
        # The URDF <inertia> tensor is written in the <inertial><origin> frame.
        # URDF's rpy gives R = Rz(y) Ry(p) Rx(r), the rotation taking inertial-
        # frame coordinates to link-frame coordinates; Rotation.E is Featherstone's
        # E = R^T, so the tensor about the centre of mass in LINK axes is
        # E^T I E, and only then does the parallel-axis term move it to the
        # link origin. Pinocchio applies the same rotation; a tensor given with a
        # rotated inertial origin (UR5e shoulder and wrists, rpy = +-pi/2 about x)
        # was previously taken unrotated and came out up to 10 % wrong.
        rx = sp.nsimplify(self.origin.translation.rx, tolerance=1e-12, rational=True)
        com_trans = np.reshape(np.array([expr.evalf() for expr in rx]),(3,3))
        
        mc = self.mass*com_trans
        mccT = np.matmul(mc,com_trans.transpose())
        
        I_inertial = np.asarray(self.inertia.to_matrix(), dtype=float)
        if self.origin.rotation is not None:
            E = np.asarray(self.origin.rotation.E.evalf(), dtype=float)
            I_link = E.transpose() @ I_inertial @ E
        else:
            I_link = I_inertial
        topLeft = I_link + mccT
        top = np.hstack((topLeft,mc))
        bottom = np.hstack((mc.transpose(),self.mass*np.eye(3)))
        # Keep every entry as computed. No magnitude is too small to be real (a
        # 1 mg fingertip has 2e-12 kg m^2), and the rounding noise a rotated
        # inertial origin leaves is ~1e-16 of the link's own tensor, harmless to
        # the dense products that read it. Adding 0.0 only turns -0.0 into 0.0.
        self.spatial_ineratia = np.vstack((top,bottom)).astype(float) + 0.0

    def get_spatial_inertia(self):
        return self.spatial_ineratia

    def get_inertia_params(self):
        # The 10 standard inertial parameters in the FROZEN GRiD/URDF regressor
        # basis (matches GRiDCodeGenerator/algorithms/_regressor.py:41-67 and
        # RBDReference/_regressor.py _BASIS_I):
        #   pi = [ m, h(3)=m*c, I_O(6)=[Ixx,Ixy,Ixz,Iyy,Iyz,Izz] ]
        # with I_O the inertia about the link-frame ORIGIN and the 6x6
        #   I(pi) = [[ I_O,        skew(h) ],
        #            [ skew(h)^T,  m * I3  ]].
        # Read these VERBATIM out of the already-built baked 6x6 so the on-device
        # divide-free scatter reconstructs the identical 6x6 BIT-FOR-BIT (the
        # mccT parallel-axis term is already folded into the stored top-left).
        S = self.spatial_ineratia
        m = S[3, 3]
        # top-right block TR = skew(h): hx=TR[2,1], hy=TR[0,2], hz=TR[1,0]
        h = [S[2, 3 + 1], S[0, 3 + 2], S[1, 3 + 0]]
        # top-left block TL = I_O (symmetric): [Ixx,Ixy,Ixz,Iyy,Iyz,Izz]
        I_O = [S[0, 0], S[0, 1], S[0, 2], S[1, 1], S[1, 2], S[2, 2]]
        return [m] + h + I_O

    def get_name(self):
        return self.name

    def get_id(self):
        return self.lid

    def get_parent_id(self):
        return self.parent_id

    def get_bfs_id(self):
        return self.bfs_id

    def get_bfs_level(self):
        return self.bfs_level

    def get_subtree(self):
        return self.subtree

    def is_world_base_frame(self):
        if self.mass == 0 and self.inertia.is_zero():
            return True
        else:
            return False

    def set_dummy(self, is_dummy=True):
        self.is_dummy = is_dummy

    def is_dummy_link(self):
        return self.is_dummy

    def has_degenerate_inertial(self):
        """Structurally-degenerate <inertial>: zero/negative mass, a non-finite
        value, or an inertia tensor that is not symmetric-positive-definite (zero,
        negative, or with an off-diagonal that breaks PD), whatever its size.
        Such a link cannot carry dynamics for a
        real moving body (e.g. rizon4's zero-inertia links). Returns False for an
        intentionally-massless dummy/world link (those are flagged is_dummy)."""
        if self.is_dummy:
            return False
        if self.mass is None or self.inertia is None:
            return True
        M = self.inertia.to_matrix().astype(float)
        if not (np.isfinite(self.mass) and np.isfinite(M).all()):
            return True
        if self.mass <= 0:
            return True
        # No size threshold: a 1 mg link is as valid as a 1 kg one, and the
        # zero tensor fails the test below (its smallest eigenvalue is 0).
        # symmetric (it is by construction) positive-definite check
        try:
            eigvals = np.linalg.eigvalsh(M)
        except np.linalg.LinAlgError:
            return True
        return bool(np.min(eigvals) <= 0.0)
