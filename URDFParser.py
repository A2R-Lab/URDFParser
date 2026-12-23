from bs4 import BeautifulSoup
import numpy as np
import sympy as sp
import copy
import warnings
from .Robot import Robot
from .Link import Link
from .Joint import Joint, Fixed_Joint
from .errors import MimicResolutionError, URDFParseError
from .wellformed import check_well_formed

class URDFParser:
    def __init__(self):
        pass
    
    def parse(
        self,
        filename,
        floating_base = False,
        using_quaternion = True,
        joint_ordering = "pinocchio_order",
        strict_inertial = False,
        reduce_couplings = True,
        planar_base = False,
    ):
        """Parse a tree-structured URDF into a Robot, or raise URDFParseError.

        Fixed joints are merged and mimic coordinates are reduced. Query
        get_num_pos()/get_num_vel() on the result instead of counting joints.
        The default free-flyer uses xyzw quaternions and local linear/angular
        velocities. strict_inertial validates moving-body inertias; root and
        synthetic decomposition links are exempt. reduce_couplings=False keeps
        every mimic / coupled joint as an independent coordinate (the full
        spanning tree) and records the couplings on robot.couplings, for the
        reference's projection of the full tree onto the independent
        coordinates. planar_base=True attaches the root link to a world link
        through a planar joint named planar_base_joint (plane normal +Z,
        identity origin), exactly as if the URDF declared that joint; the
        coordinates are [px, py, theta] and the robot is not a floating base.
        It cannot be combined with floating_base.
        """
        if floating_base and planar_base:
            raise URDFParseError(
                "floating_base and planar_base are mutually exclusive: choose "
                "one base joint for the root link.")
        self.reduce_couplings = reduce_couplings
        # strict_inertial defaults to False (lenient) to preserve every existing
        # flow: a missing/degenerate <inertial> is silently zeroed as today. When
        # True, a degenerate inertial on a real (non-root, non-dummy) link raises
        # URDFParseError naming the link instead of producing broken dynamics.
        self.strict_inertial = strict_inertial
        Joint.floating_base = floating_base
        try:
            # parse the file
            with open(filename, "r") as urdf_file:
                text = urdf_file.read()
            # BeautifulSoup repairs broken XML and may drop joints doing it
            declared = check_well_formed(text, filename)
            document = BeautifulSoup(text, "xml")
            self.soup = document.find("robot")
            if self.soup is None:
                raise URDFParseError(f"URDF '{filename}' has no <robot> element")
            kept = len(document.find_all(True))
            if kept != declared:
                # libxml2 drops the rest of a file at a very long name, attribute or comment
                raise URDFParseError(
                    f"URDF '{filename}' was read incompletely: {kept} of the {declared} elements "
                    "arrived. Look for a name, attribute or comment of extreme length.")
            # set up the robot object
            self.robot = Robot(
                self.soup["name"],
                floating_base,
                using_quaternion,
                planar_base = bool(planar_base),
            )
            self.check_link_names()
            self.check_joint_links()
            self.check_loops()
            self.check_root()
            # collect links
            self.parse_links()
            # collect joints
            self.parse_joints()
            # remove all fixed joints, renumber links and joints, and build parent and subtree lists
            resolved_joint_ordering = self.resolve_joint_ordering(joint_ordering)
            self.renumber_linksJoints(using_quaternion, resolved_joint_ordering)
            # report joint ordering to user
            self.print_joint_order()
            # return the robot object
            return copy.deepcopy(self.robot)
        except URDFParseError:
            # Typed, structured parser errors (e.g. an unsupported joint type)
            # are propagated so callers can catch and report them instead of
            # silently receiving None. This replaces the old print()+exit()
            # uncatchable SystemExit failure mode.
            raise
        except Exception as exc:
            # Preserve the cause and input path instead of silently returning
            # None for missing files, bad options, or malformed model fields.
            raise URDFParseError(f"Failed to parse URDF '{filename}': {exc}") from exc

    def resolve_joint_ordering(self, joint_ordering):
        if joint_ordering not in ("urdf_order", "alphabetical_order", "pinocchio_order"):
            raise ValueError(
                "joint_ordering must be one of 'urdf_order', 'alphabetical_order', or 'pinocchio_order'"
            )
        return joint_ordering

    def to_float(self, string_arr):
        if isinstance(string_arr, str):
            string_arr = string_arr.split()
        try:
            return [float(value) for value in string_arr]
        except Exception as exc:
            raise ValueError(f"Could not parse numeric values from {string_arr!r}") from exc

    # The checks below read the file's own elements, so a message names what the
    # user wrote. parse() adds the file name to the ValueError.

    def _declared_links(self):
        return [link["name"] for link in self.soup.find_all("link", recursive=False)]

    def _declared_joints(self):
        """(joint, parent link, child link) names in file order."""
        joints = []
        for joint in self.soup.find_all("joint", recursive=False):
            ends = [joint.find(role) for role in ("parent", "child")]
            for role, end in zip(("parent", "child"), ends):
                if end is None or not end.has_attr("link"):
                    raise ValueError(f"joint '{joint.get('name')}' has no <{role} link=\"...\"/>")
            joints.append((joint.get("name"), ends[0]["link"], ends[1]["link"]))
        return joints

    def check_link_names(self):
        links = self._declared_links()
        for name in links:
            if links.count(name) > 1:
                raise ValueError(f"link name '{name}' is declared {links.count(name)} times; "
                                 "every link needs its own name")

    def check_joint_links(self):
        links = set(self._declared_links())
        for name, parent, child in self._declared_joints():
            for role, link in (("parent", parent), ("child", child)):
                if link not in links:
                    raise ValueError(f"joint '{name}' names the {role} link '{link}', "
                                     "which the file does not declare")

    def check_loops(self):
        above = {}  # link -> (its joint, its parent link)
        for name, parent, child in self._declared_joints():
            if child in above:
                raise ValueError(f"link '{child}' is the child of joint '{above[child][0]}' and of "
                                 f"joint '{name}'; a link has one parent joint, and kinematic "
                                 "loops are not supported")
            above[child] = (name, parent)
        for link in above:
            joints, at = [], link
            while at in above and above[at][0] not in joints:
                joints.append(above[at][0])
                at = above[at][1]
            if at == link:
                raise ValueError("joints " + ", ".join(f"'{name}'" for name in joints) +
                                 f" form a closed loop through link '{link}'; kinematic loops "
                                 "are not supported")

    def check_root(self):
        links = self._declared_links()
        if not links:
            raise ValueError("the robot declares no <link>")
        children = {child for _, _, child in self._declared_joints()}
        roots = [link for link in links if link not in children]
        if len(roots) > 1:
            named = ", ".join(f"'{link}'" for link in roots[:6])
            if len(roots) > 6:
                named += f" and {len(roots) - 6} more"
            raise ValueError(f"no joint has {named} as its child link, but a robot has exactly one root link; "
                             "connect the others with a fixed joint or remove them")

    def parse_links(self):
        lid = 0
        massless = []
        for raw_link in self.soup.find_all('link', recursive=False):
            # construct link object
            curr_link = Link(raw_link["name"],lid)
            lid = lid + 1
            # parse inertial properties
            raw_inertial = raw_link.find("inertial")
            if raw_inertial == None:
                # Collected into one warning after the loop: normal for the
                # world/base link and for fixed tool or sensor frames; strict
                # mode escalates a moving massless body at validate time.
                massless.append(curr_link.name)
                curr_link.set_origin_xyz([0, 0, 0])
                curr_link.set_origin_rpy([0, 0, 0])
                curr_link.set_inertia(0, 0, 0, 0, 0, 0, 0)
                # Record the absence so strict validation can flag it if this
                # turns out NOT to be the root (a real moving body with no
                # <inertial> declared). Lenient mode keeps the legacy zeroing.
                curr_link.missing_inertial = True
            else:
                raw_origin = raw_inertial.find("origin")
                if raw_origin is None:
                    curr_link.set_origin_xyz([0.0, 0.0, 0.0])
                    curr_link.set_origin_rpy([0.0, 0.0, 0.0])
                else:
                    origin_xyz = self.to_float(raw_origin["xyz"]) if raw_origin.has_attr("xyz") else [0.0, 0.0, 0.0]
                    origin_rpy = self.to_float(raw_origin["rpy"]) if raw_origin.has_attr("rpy") else [0.0, 0.0, 0.0]
                    curr_link.set_origin_xyz(origin_xyz)
                    curr_link.set_origin_rpy(origin_rpy)
                # get mass and inertia values
                raw_inertia = raw_inertial.find("inertia")
                curr_link.set_inertia(float(raw_inertial.find("mass")["value"]), \
                                      float(raw_inertia["ixx"]), \
                                      float(raw_inertia["ixy"]), \
                                      float(raw_inertia["ixz"]), \
                                      float(raw_inertia["iyy"]), \
                                      float(raw_inertia["iyz"]), \
                                      float(raw_inertia["izz"]))
            # store
            self.robot.add_link(copy.deepcopy(curr_link))
        if massless:
            warnings.warn(
                "Links without an <inertial> element are treated as massless: ["
                + ", ".join(massless) + "]. This is expected for the world base "
                "and for fixed tool or sensor frames; a moving body without "
                "inertia is a URDF error, which strict inertial validation raises.")

    # Multi-DOF joint types that are DECOMPOSED at parse time into a chain of
    # cardinal 1-DOF sub-joints + zero-mass dummy links (Phase-6 STAGE 3). The
    # decomposition is EXACT (a Featherstone reduction through massless links)
    # and routes every emitted joint through the byte-identical Tier-A cardinal
    # machinery, so NO downstream algorithm / kernel code changes. The native
    # 6x3 `Joint.set_type('planar')` representation is retained only as the
    # numpy-reference oracle; the PARSER emits the decomposed chain. SPHERICAL is
    # NOT here (a manifold, cannot decompose -- stage 4).

    _DECOMPOSED_JOINT_TYPES = ("planar", "translation", "cartesian")

    def parse_joints(self):
        jid = 0
        for raw_joint in self.soup.find_all('joint', recursive=False):
            jtype = raw_joint["type"]
            if jtype in self._DECOMPOSED_JOINT_TYPES:
                # A multi-DOF translation/planar joint expands into a chain of
                # cardinal 1-DOF sub-joints + intermediate dummy links. The
                # chain's user-facing (q, v) order matches the native joint's
                # coordinate order (planar: [px, py, theta]; translation:
                # [x, y, z]) so a user config round-trips through the sub-joints.
                jid = self._decompose_multidof_joint(raw_joint, jtype, jid)
                continue
            # construct joint object
            curr_joint = Joint(raw_joint["name"], jid, \
                               raw_joint.find("parent")["link"], \
                               raw_joint.find("child")["link"])
            jid += 1
            # get origin position and rotation
            raw_origin = raw_joint.find("origin")
            if raw_origin is None:
                curr_joint.set_origin_xyz([0.0, 0.0, 0.0])
                curr_joint.set_origin_rpy([0.0, 0.0, 0.0])
            else:
                joint_xyz = self.to_float(raw_origin["xyz"]) if raw_origin.has_attr("xyz") else [0.0, 0.0, 0.0]
                joint_rpy = self.to_float(raw_origin["rpy"]) if raw_origin.has_attr("rpy") else [0.0, 0.0, 0.0]
                curr_joint.set_origin_xyz(joint_xyz)
                curr_joint.set_origin_rpy(joint_rpy)
            # set joint type and axis of motion for joints if applicable
            raw_axis = raw_joint.find("axis")
            if raw_axis is None or not raw_axis.has_attr("xyz"):
                if raw_joint["type"] in ("revolute", "continuous", "prismatic", "helical", "screw"):
                    raise ValueError(
                        f"joint '{raw_joint['name']}' ({raw_joint['type']}) has no <axis xyz=\"...\"/>; "
                        "write the axis out (the URDF default is xyz=\"1 0 0\")")
                curr_joint.set_type(raw_joint["type"])
            else:
                # HELICAL/SCREW (extension): URDF has no native helical type, so
                # the screw pitch is carried on the <axis> as a custom `pitch`
                # attribute (meters / radian, matching pinocchio's convention
                # translation = pitch * angle). It is ignored for non-helical
                # types. e.g. <axis xyz="0 0 1" pitch="0.05"/>.
                pitch = float(raw_axis["pitch"]) if raw_axis.has_attr("pitch") else 0.0
                curr_joint.set_type(raw_joint["type"], self.to_float(raw_axis["xyz"]), pitch=pitch)
            raw_dynamics = raw_joint.find("dynamics")
            if raw_dynamics is None:
                curr_joint.set_damping(0)
                curr_joint.set_friction(0)
            else:
                # Both <dynamics> attributes are optional per the URDF spec; a
                # missing attribute defaults to 0 (a no-op bias term).
                curr_joint.set_damping(
                    float(raw_dynamics["damping"]) if raw_dynamics.has_attr("damping") else 0
                )
                curr_joint.set_friction(
                    float(raw_dynamics["friction"]) if raw_dynamics.has_attr("friction") else 0
                )

            # parse limits (upper/lower)
            raw_limit = raw_joint.find("limit")
            jtype = raw_joint["type"]

            lower = upper = None

            if jtype in ("revolute", "prismatic", "continuous"):
                if raw_limit is not None:
                    if raw_limit.has_attr("lower"): lower = float(raw_limit["lower"])
                    if raw_limit.has_attr("upper"): upper = float(raw_limit["upper"])

                if jtype == "continuous":
                    lower = float("-inf")
                    upper = float("inf")

                if lower is None: lower = float("-inf")
                if upper is None: upper = float("inf")

                curr_joint.joint_limits = [lower, upper]

                # velocity / effort limits (both optional per URDF spec; metadata
                # only — surfaced on the handle, not consumed by any kernel).
                if raw_limit is not None:
                    if raw_limit.has_attr("velocity"):
                        curr_joint.set_velocity_limit(float(raw_limit["velocity"]))
                    if raw_limit.has_attr("effort"):
                        curr_joint.set_effort_limit(float(raw_limit["effort"]))

            # parse <mimic> tag (record by name; resolve to jid post-renumber).
            raw_mimic = raw_joint.find("mimic")
            if raw_mimic is not None:
                if not raw_mimic.has_attr("joint"):
                    raise ValueError(
                        f"Joint '{curr_joint.get_name()}' has a <mimic> tag without "
                        "a `joint` attribute."
                    )
                mimic_target_name = raw_mimic["joint"]
                mimic_multiplier = (
                    float(raw_mimic["multiplier"])
                    if raw_mimic.has_attr("multiplier") else 1.0
                )
                mimic_offset = (
                    float(raw_mimic["offset"])
                    if raw_mimic.has_attr("offset") else 0.0
                )
                if raw_mimic.has_attr("polycoef"):
                    # GRiD extension (the MuJoCo joint equality): q = sum c_i (q_l - q0)^i.
                    if raw_mimic.has_attr("multiplier") or raw_mimic.has_attr("offset"):
                        raise ValueError(
                            f"Joint '{curr_joint.get_name()}': <mimic polycoef> excludes "
                            "multiplier/offset (they are the linear polynomial)."
                        )
                    polycoef = [float(v) for v in str(raw_mimic["polycoef"]).split()]
                    q0 = float(raw_mimic["q0"]) if raw_mimic.has_attr("q0") else 0.0
                    curr_joint.set_polynomial_coupling(mimic_target_name, polycoef, q0)
                else:
                    curr_joint.set_mimic(mimic_target_name, mimic_multiplier, mimic_offset)

            # store
            self.robot.add_joint(copy.deepcopy(curr_joint))

    def _planar_plane_basis(self, axis):
        """Return the ordered in-plane/normal axes [(a), (b), (n)] for a planar
        joint's plane-normal <axis> (default +Z).

        Cardinal normal (±X/±Y/±Z): BYTE-IDENTICAL to the historical emit —
        in-plane axes are the two other cardinal units in ascending index
        order and the rotation axis is the POSITIVE cardinal unit (the
        historical convention, sign of the normal ignored).

        Skew normal: the basis comes from the MINIMAL rotation R taking +Z to
        the unit normal n (Rodrigues form of Quaternion::FromTwoVectors):
        a = R@ex, b = R@ey, rotation about n. This is the natural
        generalization of the +Z case (identical basis when n == +Z); each
        sub-joint is a Tier-B skew-axis prismatic/continuous, which the whole
        stack already supports. NOTE pinocchio's URDF loader silently IGNORES
        a planar <axis> (always XY-plane), so there is no upstream convention
        to match — ours is documented here and pinned by the equivalence test
        against a programmatic unaligned-composite pinocchio model."""
        a = np.asarray(axis, dtype=np.float64)
        nrm = np.linalg.norm(a)
        if nrm == 0.0:
            raise URDFParseError("Planar joint has a zero-length plane-normal <axis>.")
        n = a / nrm
        for index in range(3):
            if np.isclose(abs(n[index]), 1.0) and all(
                np.isclose(n[k], 0.0) for k in range(3) if k != index
            ):
                in_plane = [k for k in range(3) if k != index]
                return [
                    self._make_cardinal_unit(in_plane[0]),
                    self._make_cardinal_unit(in_plane[1]),
                    self._make_cardinal_unit(index),
                ]
        # Minimal rotation from +Z to n: R = I + [v]x + [v]x^2 / (1 + c) with
        # v = z x n, c = z . n. c > -1 here (n == -Z is cardinal, handled above).
        z = np.array([0.0, 0.0, 1.0])
        v = np.cross(z, n)
        c = float(np.dot(z, n))
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        R = np.eye(3) + vx + vx @ vx / (1.0 + c)
        return [R[:, 0].tolist(), R[:, 1].tolist(), n.tolist()]

    def _make_cardinal_unit(self, index):
        v = [0.0, 0.0, 0.0]
        v[index] = 1.0
        return v

    def _decompose_multidof_joint(self, raw_joint, jtype, jid):
        """Decompose a planar / translation joint into a chain of cardinal 1-DOF
        sub-joints joined by zero-mass dummy links (Phase-6 STAGE 3).

        The decomposition is EXACT: stacking the cardinal translations/rotation
        through massless intermediate links reproduces the multi-DOF joint's
        transform and motion subspace, while every emitted sub-joint is a
        cardinal 1-DOF revolute/prismatic -> Tier-A byte-identical machinery
        (no new kernel code). The chain's (q, v) order matches the native
        coordinate order so a user config round-trips.

          planar  -> prismatic(in-plane axis a) -> prismatic(in-plane axis b)
                     -> revolute(plane normal)        [2 dummy links]
          translation/cartesian -> prismatic X -> prismatic Y -> prismatic Z
                                                              [2 dummy links]

        The ORIGINAL joint's <origin> (fixed parent transform) is placed on the
        FIRST sub-joint; the rest are identity (the variable transforms compose
        in the joint frame, so the fixed offset belongs at the head of the
        chain). <dynamics damping/friction> apply to every sub-joint (per-DOF,
        matching pinocchio); both default to 0 -> byte-neutral.
        """
        name = raw_joint["name"]
        parent = raw_joint.find("parent")["link"]
        child = raw_joint.find("child")["link"]
        if raw_joint.find("mimic") is not None:
            raise URDFParseError(
                f"Joint '{name}' ({jtype}) is decomposed at parse time and "
                "cannot also be a <mimic> joint.")
        raw_origin = raw_joint.find("origin")
        if raw_origin is None:
            origin_xyz, origin_rpy = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        else:
            origin_xyz = self.to_float(raw_origin["xyz"]) if raw_origin.has_attr("xyz") else [0.0, 0.0, 0.0]
            origin_rpy = self.to_float(raw_origin["rpy"]) if raw_origin.has_attr("rpy") else [0.0, 0.0, 0.0]
        raw_dynamics = raw_joint.find("dynamics")
        damping = friction = 0.0
        if raw_dynamics is not None:
            damping = float(raw_dynamics["damping"]) if raw_dynamics.has_attr("damping") else 0.0
            friction = float(raw_dynamics["friction"]) if raw_dynamics.has_attr("friction") else 0.0

        normal = [0.0, 0.0, 1.0]
        if jtype == "planar":
            raw_axis = raw_joint.find("axis")
            if raw_axis is not None:
                normal = self.to_float(raw_axis["xyz"])
        return self._emit_decomposed_chain(
            name, jtype, parent, child, jid, origin_xyz, origin_rpy,
            damping, friction, normal)

    def _emit_decomposed_chain(self, name, jtype, parent, child, jid,
                               origin_xyz, origin_rpy, damping, friction, normal):
        """Add the sub-joints and dummy links of one decomposed joint to the
        robot and return the next free joint id. Shared by the URDF path
        (_decompose_multidof_joint) and by the planar_base option, so the two
        produce the same chain."""
        # Build the ordered list of (sub-joint type, cardinal axis). The order
        # IS the user-facing (q, v) order.
        if jtype == "planar":
            axis_a, axis_b, axis_n = self._planar_plane_basis(normal)
            steps = [
                ("prismatic", axis_a),
                ("prismatic", axis_b),
                # CONTINUOUS (not revolute): a URDF planar joint imposes NO limit
                # on the in-plane rotation -- continuous is handled identically to
                # revolute in the dynamics, but is correctly treated as unbounded
                # (no joint-limit table entry). Using `revolute` here would emit an
                # infinite limit literal.
                ("continuous", axis_n),
            ]
        else:  # translation / cartesian: pure 3-DOF translation
            steps = [
                ("prismatic", self._make_cardinal_unit(0)),
                ("prismatic", self._make_cardinal_unit(1)),
                ("prismatic", self._make_cardinal_unit(2)),
            ]

        nsteps = len(steps)
        # Intermediate dummy links (nsteps - 1): zero-mass, zero-inertia, flagged
        # is_dummy so the world-base-frame heuristic + strict-inertial check skip
        # them (a massless link is NOT the base just because it has no inertia).
        dummy_names = [f"{name}__dummy{k}" for k in range(nsteps - 1)]
        for dname in dummy_names:
            dummy = Link(dname, len(self.robot.links))
            dummy.set_origin_xyz([0.0, 0.0, 0.0])
            dummy.set_origin_rpy([0.0, 0.0, 0.0])
            dummy.set_inertia(0, 0, 0, 0, 0, 0, 0)
            dummy.set_dummy(True)
            self.robot.add_link(copy.deepcopy(dummy))

        chain_links = [parent] + dummy_names + [child]
        for k, (sub_type, axis) in enumerate(steps):
            sub_name = f"{name}__sub{k}" if nsteps > 1 else name
            sub = Joint(sub_name, jid, chain_links[k], chain_links[k + 1])
            jid += 1
            if k == 0:
                sub.set_origin_xyz(origin_xyz)
                sub.set_origin_rpy(origin_rpy)
            else:
                sub.set_origin_xyz([0.0, 0.0, 0.0])
                sub.set_origin_rpy([0.0, 0.0, 0.0])
            sub.set_type(sub_type, axis)
            sub.set_damping(damping)
            sub.set_friction(friction)
            sub.joint_limits = [float("-inf"), float("inf")]
            self.robot.add_joint(copy.deepcopy(sub))
        return jid

    def remove_fixed_joints(self):
        # start at the leaves and work upwards
        for curr_joint in reversed(self.robot.get_joints_ordered_by_id()):
            if curr_joint.jtype == "fixed":
                # updated fixed transforms and parents of grandchild_joints
                # to account for the additional fixed transform
                # X_grandchild = X_granchild * X_child
                for gcjoint in self.robot.get_joints_by_parent_name(curr_joint.child):
                    gcjoint.set_parent(curr_joint.get_parent())
                    gcjoint.set_transformation_matrix(gcjoint.get_transformation_matrix() * curr_joint.get_transformation_matrix())
                    gcjoint.set_transformation_matrix_hom(
                        curr_joint.get_transformation_matrix_hom() * gcjoint.get_transformation_matrix_hom()
                    )
                # combine inertia tensors of child and parent at parent
                # note:  if X is the transform from A to B the I_B = X^T I_A X
                # note2: inertias in the same from add so I_parent_final = I_parent + X^T I_child X
                child_link = self.robot.get_link_by_name(curr_joint.child)
                parent_link = self.robot.get_link_by_name(curr_joint.parent)
                child_I = child_link.get_spatial_inertia()
                curr_Xmat = np.reshape(np.array(curr_joint.get_transformation_matrix()).astype(float),(6,6))
                transformed_Imat = np.matmul(np.matmul(np.transpose(curr_Xmat),child_I),curr_Xmat)
                parent_link.set_spatial_inertia(parent_link.get_spatial_inertia() + transformed_Imat)
                
                # save the fixed joint for later
                joint_hom = sp.matrix2numpy(curr_joint.get_transformation_matrix_hom()).astype(float)
                parent_joints = self.robot.get_joints_by_child_name(parent_link.get_name())
                parent_joint = parent_joints[0] if parent_joints else None
                parent_joint_name = parent_joint.get_name() if parent_joint is not None else -1
                fj = Fixed_Joint(curr_joint.get_id(), curr_joint.get_name(), parent_joint_name, joint_hom)
                self.robot.add_fixed_joint(fj)
                # update any fixed joints that had the current joint as the parent
                for fixed_joint in self.robot.fixed_joints:
                    if fixed_joint.parent_name == curr_joint.get_name():
                        fixed_joint.set_parent(parent_joint_name)
                        new_hom = joint_hom @ fixed_joint.get_transformation_matrix_hom()
                        fixed_joint.set_transformation_matrix_hom(new_hom)

                # delete the bypassed fixed joint and link
                self.robot.remove_joint(curr_joint)
                self.robot.remove_link(child_link)
        
        # renumber fixed joints (arbitarily) starting at the highest joint id to avoid conflicts with existing joint ids
        total_joints = self.robot.get_num_joints()
        for fj_id in range(len(self.robot.fixed_joints)):
            self.robot.fixed_joints[fj_id].set_id(total_joints + fj_id)

    def build_subtree_lists(self):
        subtree_lid_lists = {}
        # initialize all subtrees to include itself
        for lid in self.robot.get_links_dict_by_id().keys():
            subtree_lid_lists[lid] = [lid]
        # start at the leaves and build up!
        for curr_joint in self.robot.get_joints_ordered_by_id(reverse=True):
            parent_lid = self.robot.get_link_by_name(curr_joint.parent).get_id()
            child_lid = self.robot.get_link_by_name(curr_joint.child).get_id()
            # add the child's subtree list to the parent (includes the child)
            if child_lid in subtree_lid_lists.keys():
                subtree_lid_lists[parent_lid] = list(set(subtree_lid_lists[parent_lid]).union(set(subtree_lid_lists[child_lid])))
        # save to the links
        for link in self.robot.links:
            curr_subtree = subtree_lid_lists[link.get_id()]
            link.set_subtree(copy.deepcopy(curr_subtree))

    def sort_child_joints(self, child_joints, joint_ordering):
        if joint_ordering == "urdf_order":
            return child_joints
        if joint_ordering == "alphabetical_order":
            return sorted(child_joints, key=lambda joint: joint.name)
        if joint_ordering == "pinocchio_order":
            return sorted(child_joints, key=lambda joint: (joint.child, joint.name))
        raise ValueError(
            "joint_ordering must be one of 'urdf_order', 'alphabetical_order', or 'pinocchio_order'"
        )

    def dfs_order_update(self, parent_name, joint_ordering = "pinocchio_order", next_lid = 0, next_jid = 0):
        while True:
            child_joints = self.robot.get_joints_by_parent_name(parent_name)
            parent_id = self.robot.get_link_by_name(parent_name).lid
            child_joints = self.sort_child_joints(child_joints, joint_ordering)
            for curr_joint in child_joints:
                # save the new id
                curr_joint.set_id(next_jid)
                # save the next_lid to the child
                child = self.robot.get_link_by_name(curr_joint.child)
                child.set_id(next_lid)
                child.set_parent_id(parent_id)
                # recurse
                next_lid, next_jid = self.dfs_order_update(child.name, joint_ordering, next_lid + 1, next_jid + 1)
            # return to parent
            return next_lid, next_jid

    def bfs_order(self, root_name):
        # initialize
        next_lid = 0
        next_jid = 0
        next_parent_names = [(root_name,-1)]
        self.robot.get_link_by_name(root_name).set_bfs_id(-1)
        self.robot.get_link_by_name(root_name).set_bfs_level(-1)
        # until there are no parent to parse
        while len(next_parent_names) != 0:
            # get the next parent and save its level
            (parent_name, parent_level) = next_parent_names.pop(0)
            next_level = parent_level + 1
            # then until there are no children to parse (of that parent)
            child_joints = self.robot.get_joints_by_parent_name(parent_name)
            while len(child_joints) != 0:
                # update the current link
                curr_joint = child_joints.pop(0)
                curr_joint.set_bfs_id(next_jid)
                curr_joint.set_bfs_level(next_level)
                # append the child to the list of future possible parents
                curr_child_name = curr_joint.get_child()
                next_parent_names.append((curr_child_name,next_level))
                # update the child
                curr_link = self.robot.get_link_by_name(curr_child_name)
                curr_link.set_bfs_id(next_lid)
                curr_link.set_bfs_level(next_level)
                # update the global lid, jid
                next_lid += 1
                next_jid += 1

    def floating_base_adjust(self, root_link_name, using_quaternion = True):
        if not self.robot.floating_base:
            return root_link_name
        if root_link_name == "world":
            root_children = self.robot.get_joints_by_parent_name("world")
            if len(root_children) != 1:
                raise ValueError(
                    "Floating-base conversion for an explicit URDF world root currently expects "
                    f"exactly one child joint from 'world', found {len(root_children)}."
                )
            floating_joint = root_children[0]
            if floating_joint.get_child() == "world":
                raise ValueError(
                    "Floating-base conversion encountered an invalid self-loop from 'world' to 'world'."
                )
            floating_joint.name = "floating_base_joint"
            floating_joint.using_quaternion = using_quaternion
            floating_joint.set_type("floating")
            floating_joint.set_damping(0)
            return "world"
        # add world link
        world = Link("world",-2) # -2 is temporary and unique
        world.set_origin_xyz([0, 0, 0])
        world.set_origin_rpy([0, 0, 0])
        world.set_inertia(0, 0, 0, 0, 0, 0, 0)
        self.robot.add_link(copy.deepcopy(world))
        # add floating joint
        floating_joint = Joint("floating_base_joint", -2, "world", root_link_name, using_quaternion)
        floating_joint.set_origin_xyz([0,0,0])
        floating_joint.set_origin_rpy([0,0,0])
        floating_joint.set_type("floating")
        floating_joint.set_damping(0)
        self.robot.add_joint(copy.deepcopy(floating_joint))
        return "world" # world link is now the root

    PLANAR_BASE_JOINT_NAME = "planar_base_joint"

    def planar_base_adjust(self, root_link_name):
        """Attach the root link to a world link through a planar joint named
        planar_base_joint (plane normal +Z), when the planar_base option is set.

        The chain is emitted by the same routine that decomposes a URDF planar
        joint, so the result equals a URDF that declares the joint. When the
        URDF root is already an explicit world link, it must have exactly one
        child joint and that joint must be fixed; the fixed joint is replaced
        and its origin is kept on the first sub-joint, as floating_base_adjust
        keeps it on the floating joint."""
        if not getattr(self.robot, "planar_base", False):
            return root_link_name
        name = self.PLANAR_BASE_JOINT_NAME
        taken = [j.get_name() for j in self.robot.get_joints_ordered_by_id()
                 if j.get_name() == name or j.get_name().startswith(name + "__sub")]
        taken += [l.get_name() for l in self.robot.get_links_ordered_by_id()
                  if l.get_name().startswith(name + "__dummy")]
        if taken:
            raise URDFParseError(
                f"planar_base=True would add a joint named '{name}', but the URDF "
                f"already uses {sorted(taken)}. Parse it without planar_base.")
        next_jid = max([j.get_id() for j in self.robot.get_joints_ordered_by_id()], default=-1) + 1
        origin_xyz, origin_rpy = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        if root_link_name == "world":
            root_children = self.robot.get_joints_by_parent_name("world")
            if len(root_children) != 1:
                raise URDFParseError(
                    "Planar-base conversion for an explicit URDF world root expects "
                    f"exactly one child joint from 'world', found {len(root_children)}.")
            base_joint = root_children[0]
            if base_joint.jtype != "fixed":
                raise URDFParseError(
                    "Planar-base conversion for an explicit URDF world root expects the "
                    f"joint from 'world' to be fixed; '{base_joint.get_name()}' is "
                    f"{base_joint.jtype}.")
            child = base_joint.get_child()
            if child == "world":
                raise URDFParseError(
                    "Planar-base conversion encountered an invalid self-loop from 'world' to 'world'.")
            translation = base_joint.origin.translation
            rotation = base_joint.origin.rotation
            origin_xyz = [translation.x, translation.y, translation.z]
            origin_rpy = [rotation.r, rotation.p, rotation.y]
            self.robot.remove_joint(base_joint)
        else:
            if self.robot.get_link_by_name("world") is not None:
                raise URDFParseError(
                    "planar_base=True adds a root link named 'world', but the URDF "
                    "already has a non-root link with that name.")
            child = root_link_name
            world = Link("world", -2) # -2 is temporary and unique
            world.set_origin_xyz([0, 0, 0])
            world.set_origin_rpy([0, 0, 0])
            world.set_inertia(0, 0, 0, 0, 0, 0, 0)
            # A URDF world link has no <inertial>; record the same absence.
            world.missing_inertial = True
            self.robot.add_link(copy.deepcopy(world))
        self._emit_decomposed_chain(
            name, "planar", "world", child, next_jid, origin_xyz, origin_rpy,
            0.0, 0.0, [0.0, 0.0, 1.0])
        return "world"

    def renumber_linksJoints(self, using_quaternion = True, joint_ordering = "pinocchio_order"):
        # find the root link
        link_names = set([link.name for link in self.robot.get_links_ordered_by_id()])
        links_that_are_children = set([joint.get_child() for joint in self.robot.get_joints_ordered_by_id()])
        root_link_name = list(link_names.difference(links_that_are_children))[0]
        # adjust for floating base if applicable
        root_link_name = self.floating_base_adjust(root_link_name, using_quaternion)
        # adjust for planar base if applicable (exclusive with floating base)
        root_link_name = self.planar_base_adjust(root_link_name)
        # start renumbering at -1
        self.robot.get_link_by_name(root_link_name).set_id(-1)
        # generate the standard dfs ordering of joints/links
        self.dfs_order_update(root_link_name, joint_ordering)
        # remove all fixed joints where applicable (merge links)
        self.remove_fixed_joints()
        # recompute the dfs ordering of joints/links to account for removed fixed joints
        self.dfs_order_update(root_link_name, joint_ordering)
        # also save a bfs parse ordering and levels of joints/links and build subtree lists
        self.bfs_order(root_link_name)
        self.build_subtree_lists()
        # resolve <mimic> targets now that final jids are stable
        self.resolve_mimic_targets()
        if not getattr(self, "reduce_couplings", True):
            self.release_couplings()
        self.robot.refresh_joint_metadata()
        # the renumbered root link is the (intentionally massless) base frame;
        # flag it so strict inertial validation never rejects it.
        root_link = self.robot.get_link_by_name(root_link_name)
        if root_link is not None:
            root_link.set_dummy(True)
        self.validate_inertials(root_link_name)

    def validate_inertials(self, root_link_name):
        """Guard against a degenerate/missing <inertial> on a real moving body
        (zero or non-positive-definite mass/inertia → singular/broken dynamics).
        The root/base frame and dummy links are exempt (intentionally massless).
        strict_inertial=True RAISES; lenient mode (the default) now WARNS instead
        of silently zeroing (the silent path was a footgun — e.g. rizon4's
        zero-inertia links produced broken dynamics with no signal)."""
        strict = getattr(self, "strict_inertial", False)
        bad = [link.get_name() for link in self.robot.get_links_ordered_by_id()
               if link.get_name() != root_link_name and not link.is_dummy_link()
               and (getattr(link, "missing_inertial", False) or link.has_degenerate_inertial())]
        if not bad:
            return
        msg = (f"Link(s) {bad} have a degenerate/missing <inertial> (zero or "
               "non-positive-definite mass/inertia), which yields singular/broken "
               "dynamics. Provide a valid <inertial>, or parse with "
               "strict_inertial=True to reject this as an error.")
        if strict:
            raise URDFParseError(msg)
        warnings.warn("URDFParser: " + msg, stacklevel=2)

    def resolve_mimic_targets(self):
        """Resolve each mimic joint's `mimic_joint_name` to its current jid.

        Must run after the final renumbering pass so `mimic_target_id` is
        stable. Fails loudly (`ValueError`) if a mimic joint references a
        joint that isn't part of the parsed model — silently dropping such
        a relation produces wrong dynamics derivatives downstream (the bug
        this support closes).

        Chained mimics (a mimic whose target is itself a mimic) are FLATTENED
        here so every consumer sees a one-hop table: q_c = m_c*(m_b*q_a + o_b)
        + o_c composes to target=a, multiplier=m_c*m_b, offset=m_c*o_b + o_c,
        applied transitively to any depth. Each chain is walked over a
        SNAPSHOT of the raw URDF relations (never the partially-flattened
        state, which would double-count hops). A chain ending at a
        mimic-of-fixed degenerates to the same constant the one-hop case does
        (target_id=-1 with the constant folded into `mimic_offset`). Mimic
        cycles raise MimicResolutionError.
        """
        mimic_joints = [
            j for j in self.robot.get_joints_ordered_by_id()
            if getattr(j, "is_mimic", False)
        ]
        # Raw one-hop relations as written in the URDF, keyed by joint name.
        raw = {
            j.get_name(): (
                j.get_mimic_joint_name(),
                j.get_mimic_multiplier() if j.is_linear_coupling() else None,
                j.get_mimic_offset() if j.is_linear_coupling() else None,
            )
            for j in mimic_joints
        }
        for joint in mimic_joints:
            target_name, multiplier, offset = raw[joint.get_name()]
            if not joint.is_linear_coupling():
                # A polynomial follower composes with nothing: its leader must
                # own a coordinate (no chains through or into a polynomial).
                if target_name in raw:
                    raise MimicResolutionError(
                        f"Joint '{joint.get_name()}' is a polynomial follower of "
                        f"'{target_name}', which is itself a follower; chains through a "
                        "polynomial coupling are not supported.")
                target = self.robot.get_joint_by_name(target_name)
                if target is None:
                    raise MimicResolutionError(
                        f"Joint '{joint.get_name()}' is a polynomial follower of unknown or "
                        f"fixed joint '{target_name}'.")
                joint.mimic_target_id = target.get_id()
                continue
            if any((not self.robot.get_joint_by_name(n).is_linear_coupling())
                   for n in [target_name] if n in raw and self.robot.get_joint_by_name(n) is not None):
                raise MimicResolutionError(
                    f"Joint '{joint.get_name()}' mimics '{target_name}', a polynomial follower; "
                    "chains through a polynomial coupling are not supported.")
            visited = {joint.get_name()}
            while target_name in raw:
                if target_name in visited:
                    raise MimicResolutionError(
                        f"Joint '{joint.get_name()}' is part of a mimic cycle "
                        f"through '{target_name}'."
                    )
                visited.add(target_name)
                # Fold this hop and keep walking: q = m*(m_t*q_t + o_t) + o.
                next_name, hop_mult, hop_off = raw[target_name]
                offset = multiplier * hop_off + offset
                multiplier = multiplier * hop_mult
                target_name = next_name
            target = self.robot.get_joint_by_name(target_name)
            if target is None:
                # Mimic (chain) of a fixed joint: a constant coordinate, so
                # this joint degenerates to a constant too. The accumulated
                # offset IS that constant (q_fixed contributes 0); keep it in
                # mimic_offset and leave mimic_target_id as -1, dof=0.
                if self.robot.get_fixed_joint_by_name(target_name) is not None:
                    joint.mimic_target_id = -1
                    # This is the resolved derivative with respect to independent
                    # coordinates, not the raw URDF coefficient of q_fixed=0.
                    joint.mimic_multiplier = 0.0
                    joint.mimic_offset = offset
                    continue
                raise MimicResolutionError(
                    f"Joint '{joint.get_name()}' mimics unknown joint "
                    f"'{target_name}'. Available joints: "
                    f"{[j.get_name() for j in self.robot.get_joints_ordered_by_id()]}"
                )
            joint.mimic_target_id = target.get_id()
            joint.mimic_multiplier = multiplier
            joint.mimic_offset = offset

    def release_couplings(self):
        """Full-tree mode (reduce_couplings=False): every follower becomes an
        independent joint again and the resolved couplings are recorded on
        robot.couplings as dicts {follower, leader, kind, multiplier, offset,
        polycoef, q0} (names and the resolved joint ids), for the projection
        of the full tree onto the independent coordinates."""
        records = self.robot.coupling_records()
        for joint in self.robot.get_joints_ordered_by_id():
            if getattr(joint, "is_mimic", False):
                joint.is_mimic = False
                joint.coupling_kind = None
        self.robot.couplings = records

    def print_joint_order(self):
        print("------------------------------------------")
        print("Assumed Input Joint Configuration Ordering")
        print("------------------------------------------")
        for curr_joint in self.robot.get_joints_ordered_by_id():
            print(curr_joint.get_name())
        print("------------------------------------------")
        print("Total of n = " + str(self.robot.get_num_vel()) + " dof")
        print("Total of n = " + str(self.robot.get_num_joints()) + " joints")
        print("Total of n = " + str(self.robot.get_num_links()) + (" links (including world frame for floating base)" \
                                                                   if self.robot.floating_base else " links"))
        print("------------------------------------------")
        print("Fixed Joints Found (if any):")
        print("------------------------------------------")
        for fj in self.robot.fixed_joints:
            print(fj.get_name() + " (id: " + str(fj.get_id()) + ", parent: " + str(fj.parent_name) + ")")
        print("------------------------------------------")
