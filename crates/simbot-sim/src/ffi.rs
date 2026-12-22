//! Sole unsafe FFI boundary for MuJoCo.
//!
//! Bindings are generated from the installed MuJoCo 4.x headers at build time.
//! All other modules in the workspace access MuJoCo through the safe wrappers
//! in this module; no other file contains `unsafe`.

#![allow(
    dead_code,
    unused_imports,
    clippy::all,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unsafe_code
)]

use std::{
    ffi::{CStr, CString},
    fmt,
    os::raw::{c_char, c_int},
    path::Path,
};

include!(concat!(env!("OUT_DIR"), "/mujoco_bindings.rs"));

const LIST_SEPARATOR: char = '\u{1f}';

/// MuJoCo joint type constant for a free joint.
pub const JOINT_FREE: i32 = mjtJoint_mjJNT_FREE as i32;
/// MuJoCo joint type constant for a ball joint.
pub const JOINT_BALL: i32 = mjtJoint_mjJNT_BALL as i32;
/// MuJoCo joint type constant for a slide joint.
pub const JOINT_SLIDE: i32 = mjtJoint_mjJNT_SLIDE as i32;
/// MuJoCo joint type constant for a hinge joint.
pub const JOINT_HINGE: i32 = mjtJoint_mjJNT_HINGE as i32;

/// MuJoCo integrator constant for the discrete integrator.
pub const INTEGRATOR_DISCRETE: i32 = mjtIntegrator_mjINT_DISCRETE as i32;
/// MuJoCo friction cone constant for an elliptic cone.
pub const CONE_ELLIPTIC: i32 = mjtCone_mjCONE_ELLIPTIC as i32;

/// MuJoCo geom type constant for a plane.
pub const GEOM_PLANE: i32 = mjtGeom_mjGEOM_PLANE as i32;
/// MuJoCo geom type constant for a box.
pub const GEOM_BOX: i32 = mjtGeom_mjGEOM_BOX as i32;
/// MuJoCo geom type constant for a mesh.
pub const GEOM_MESH: i32 = mjtGeom_mjGEOM_MESH as i32;

/// MuJoCo installation metadata captured by the pkg-config build probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MujocoBuildInfo {
    /// Version reported by the `mujoco.pc` pkg-config file.
    pub pkg_config_version: String,
    /// Include paths reported by pkg-config.
    pub include_paths: Vec<String>,
    /// Library search paths reported by pkg-config.
    pub library_paths: Vec<String>,
    /// Library names reported by pkg-config.
    pub libraries: Vec<String>,
}

impl fmt::Display for MujocoBuildInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "pkg-config {} (include: {}; library: {}; libs: {})",
            self.pkg_config_version,
            join_for_display(&self.include_paths),
            join_for_display(&self.library_paths),
            join_for_display(&self.libraries),
        )
    }
}

/// Return the MuJoCo build metadata captured by `build.rs`.
pub fn build_info() -> MujocoBuildInfo {
    MujocoBuildInfo {
        pkg_config_version: env!("SIMBOT_MUJOCO_PKG_VERSION").to_owned(),
        include_paths: split_list(env!("SIMBOT_MUJOCO_INCLUDE_PATHS")),
        library_paths: split_list(env!("SIMBOT_MUJOCO_LIBRARY_PATHS")),
        libraries: split_list(env!("SIMBOT_MUJOCO_LIBRARIES")),
    }
}

/// Return the MuJoCo version string from the linked library via
/// `mj_versionString`.
pub fn runtime_version_string() -> &'static str {
    // SAFETY: `mj_versionString` takes no arguments and returns a pointer to
    // a NUL-terminated string owned by the MuJoCo library for its lifetime.
    let pointer = unsafe { mj_versionString() };
    if pointer.is_null() {
        return "unknown";
    }

    // SAFETY: the pointer was checked for null and points to a NUL-terminated
    // string whose ownership remains with MuJoCo.
    let c_string = unsafe { CStr::from_ptr(pointer) };
    c_string.to_str().unwrap_or("invalid UTF-8")
}

/// Return the integer MuJoCo version from the linked library.
pub fn runtime_version() -> i32 {
    // SAFETY: `mj_version` is a pure C function with no preconditions.
    unsafe { mj_version() }
}

/// Return the MuJoCo header version compiled into the generated bindings.
pub fn header_version() -> i32 {
    mjVERSION_HEADER as i32
}

/// A safe, owned wrapper around a compiled MuJoCo model.
///
/// The model is immutable after compilation. The raw pointer is owned by this
/// wrapper and freed exactly once on drop.
pub struct MujocoModel {
    raw: *mut mjModel,
}

impl fmt::Debug for MujocoModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MujocoModel")
            .field("nbody", &self.nbody())
            .field("njnt", &self.njnt())
            .field("nq", &self.nq())
            .field("nv", &self.nv())
            .field("nu", &self.nu())
            .finish()
    }
}

impl Drop for MujocoModel {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `raw` was returned by `mj_loadXML` and is not used after
            // this drop.
            unsafe { mj_deleteModel(self.raw) };
        }
    }
}

impl MujocoModel {
    /// Load and compile an MJCF or URDF model from `path`.
    pub fn load_xml(path: &Path) -> Result<Self, String> {
        let path_text = path.to_str().ok_or_else(|| {
            format!("MuJoCo model path is not valid UTF-8: {}", path.display())
        })?;
        let c_path = CString::new(path_text).map_err(|_| {
            format!("MuJoCo model path contains a NUL byte: {}", path.display())
        })?;
        let mut error = [0 as c_char; 1024];
        // SAFETY: `c_path` is NUL-terminated; `error` is a valid writable
        // buffer of the supplied size; no VFS is used.
        let raw = unsafe {
            mj_loadXML(
                c_path.as_ptr(),
                std::ptr::null(),
                error.as_mut_ptr(),
                error.len() as c_int,
            )
        };
        if raw.is_null() {
            // SAFETY: `error` is zero-initialized and MuJoCo NUL-terminates any
            // message written into it.
            let message = unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_owned();
            return Err(if message.is_empty() {
                format!("MuJoCo failed to load {}", path.display())
            } else {
                format!("failed to load {}: {message}", path.display())
            });
        }
        Ok(Self { raw })
    }

    fn model(&self) -> &mjModel {
        // SAFETY: `self.raw` is a non-null model owned by `self` for its
        // lifetime and MuJoCo models are immutable after compilation.
        unsafe { &*self.raw }
    }

    /// Number of bodies, including the world body.
    pub fn nbody(&self) -> usize {
        count(self.model().nbody)
    }

    /// Number of joints.
    pub fn njnt(&self) -> usize {
        count(self.model().njnt)
    }

    /// Number of generalized position coordinates.
    pub fn nq(&self) -> usize {
        count(self.model().nq)
    }

    /// Number of generalized velocity coordinates.
    pub fn nv(&self) -> usize {
        count(self.model().nv)
    }

    /// Number of scalar actuator controls.
    pub fn nu(&self) -> usize {
        count(self.model().nu)
    }

    /// Number of actuators.
    pub fn nactuator(&self) -> usize {
        count(self.model().nactuator)
    }

    /// Number of geoms.
    pub fn ngeom(&self) -> usize {
        count(self.model().ngeom)
    }

    /// Number of sites.
    pub fn nsite(&self) -> usize {
        count(self.model().nsite)
    }

    /// Number of cameras.
    pub fn ncam(&self) -> usize {
        count(self.model().ncam)
    }

    /// Number of predefined geom contact pairs.
    pub fn npair(&self) -> usize {
        count(self.model().npair)
    }

    /// Number of excluded body pairs.
    pub fn nexclude(&self) -> usize {
        count(self.model().nexclude)
    }

    /// Number of bodies with mocap data.
    pub fn nmocap(&self) -> usize {
        count(self.model().nmocap)
    }

    /// Number of equality constraints.
    pub fn neq(&self) -> usize {
        count(self.model().neq)
    }

    /// Number of tendons.
    pub fn ntendon(&self) -> usize {
        count(self.model().ntendon)
    }

    /// Simulation timestep in seconds.
    pub fn timestep(&self) -> f64 {
        self.model().opt.timestep
    }

    /// Integrator enum value.
    pub fn integrator(&self) -> i32 {
        self.model().opt.integrator
    }

    /// Friction cone enum value.
    pub fn cone(&self) -> i32 {
        self.model().opt.cone
    }

    /// Gravity vector in m/s^2.
    pub fn gravity(&self) -> [f64; 3] {
        self.model().opt.gravity
    }

    /// Return the name of a body, joint, geom, site, camera, or actuator.
    fn object_name(&self, object_type: mjtObj, id: usize) -> Option<String> {
        if id >= self.object_count(object_type) {
            return None;
        }
        // SAFETY: `id` is within the compiled model's range for `object_type`,
        // and `mj_id2name` returns a bounded NUL-terminated string or null.
        let pointer =
            unsafe { mj_id2name(self.raw, object_type as c_int, id as c_int) };
        if pointer.is_null() {
            return None;
        }
        // SAFETY: the returned pointer is a NUL-terminated string owned by the
        // model, which outlives this borrow.
        Some(
            unsafe { CStr::from_ptr(pointer) }
                .to_string_lossy()
                .into_owned(),
        )
    }

    fn object_count(&self, object_type: mjtObj) -> usize {
        if object_type == mjtObj_mjOBJ_BODY {
            self.nbody()
        } else if object_type == mjtObj_mjOBJ_JOINT {
            self.njnt()
        } else if object_type == mjtObj_mjOBJ_GEOM {
            self.ngeom()
        } else if object_type == mjtObj_mjOBJ_SITE {
            self.nsite()
        } else if object_type == mjtObj_mjOBJ_CAMERA {
            self.ncam()
        } else if object_type == mjtObj_mjOBJ_ACTUATOR {
            self.nactuator()
        } else {
            0
        }
    }

    fn find_object(&self, object_type: mjtObj, name: &str) -> Option<usize> {
        let c_name = CString::new(name).ok()?;
        // SAFETY: `c_name` is NUL-terminated and the model is valid.
        let id = unsafe {
            mj_name2id(self.raw, object_type as c_int, c_name.as_ptr())
        };
        if id < 0 {
            return None;
        }
        let id = usize::try_from(id).ok()?;
        (id < self.object_count(object_type)).then_some(id)
    }

    /// Find a body id by name.
    pub fn find_body(&self, name: &str) -> Option<usize> {
        self.find_object(mjtObj_mjOBJ_BODY, name)
    }

    /// Find a joint id by name.
    pub fn find_joint(&self, name: &str) -> Option<usize> {
        self.find_object(mjtObj_mjOBJ_JOINT, name)
    }

    /// Find a geom id by name.
    pub fn find_geom(&self, name: &str) -> Option<usize> {
        self.find_object(mjtObj_mjOBJ_GEOM, name)
    }

    /// Find an actuator id by name.
    pub fn find_actuator(&self, name: &str) -> Option<usize> {
        self.find_object(mjtObj_mjOBJ_ACTUATOR, name)
    }

    /// Return a body name.
    pub fn body_name(&self, id: usize) -> Option<String> {
        self.object_name(mjtObj_mjOBJ_BODY, id)
    }

    /// Return a joint name.
    pub fn joint_name(&self, id: usize) -> Option<String> {
        self.object_name(mjtObj_mjOBJ_JOINT, id)
    }

    /// Return a geom name.
    pub fn geom_name(&self, id: usize) -> Option<String> {
        self.object_name(mjtObj_mjOBJ_GEOM, id)
    }

    /// Return an actuator name.
    pub fn actuator_name(&self, id: usize) -> Option<String> {
        self.object_name(mjtObj_mjOBJ_ACTUATOR, id)
    }

    fn int_at(&self, pointer: *const c_int, index: usize) -> Option<i32> {
        if pointer.is_null() {
            return None;
        }
        // SAFETY: callers only index arrays bounded by their owning model
        // dimension.
        Some(unsafe { *pointer.add(index) })
    }

    fn scalar_at(&self, pointer: *const f64, index: usize) -> Option<f64> {
        if pointer.is_null() {
            return None;
        }
        // SAFETY: callers only index arrays bounded by their owning model
        // dimension.
        Some(unsafe { *pointer.add(index) })
    }

    fn arr3_at(&self, pointer: *const f64, index: usize) -> Option<[f64; 3]> {
        if pointer.is_null() {
            return None;
        }
        let mut out = [0.0; 3];
        // SAFETY: callers only index arrays bounded by their owning model
        // dimension.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.add(index * 3),
                out.as_mut_ptr(),
                3,
            );
        }
        Some(out)
    }

    fn arr4_at(&self, pointer: *const f64, index: usize) -> Option<[f64; 4]> {
        if pointer.is_null() {
            return None;
        }
        let mut out = [0.0; 4];
        // SAFETY: callers only index arrays bounded by their owning model
        // dimension.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.add(index * 4),
                out.as_mut_ptr(),
                4,
            );
        }
        Some(out)
    }

    /// Parent body id for `body_id`.
    pub fn body_parent(&self, body_id: usize) -> Option<usize> {
        if body_id >= self.nbody() {
            return None;
        }
        let value = self.int_at(self.model().body_parentid, body_id)?;
        usize::try_from(value).ok()
    }

    /// Number of joints on `body_id`.
    pub fn body_jntnum(&self, body_id: usize) -> Option<usize> {
        if body_id >= self.nbody() {
            return None;
        }
        let value = self.int_at(self.model().body_jntnum, body_id)?;
        usize::try_from(value).ok()
    }

    /// Start address of the joints on `body_id`, or `None` if it has none.
    pub fn body_jntadr(&self, body_id: usize) -> Option<usize> {
        if body_id >= self.nbody() {
            return None;
        }
        let value = self.int_at(self.model().body_jntadr, body_id)?;
        usize::try_from(value).ok()
    }

    /// Number of degrees of freedom on `body_id`.
    pub fn body_dofnum(&self, body_id: usize) -> Option<usize> {
        if body_id >= self.nbody() {
            return None;
        }
        let value = self.int_at(self.model().body_dofnum, body_id)?;
        usize::try_from(value).ok()
    }

    /// Number of geoms belonging to `body_id`.
    pub fn body_geomnum(&self, body_id: usize) -> Option<usize> {
        if body_id >= self.nbody() {
            return None;
        }
        let value = self.int_at(self.model().body_geomnum, body_id)?;
        usize::try_from(value).ok()
    }

    /// Start address of the geoms belonging to `body_id`.
    pub fn body_geomadr(&self, body_id: usize) -> Option<usize> {
        if body_id >= self.nbody() {
            return None;
        }
        let value = self.int_at(self.model().body_geomadr, body_id)?;
        usize::try_from(value).ok()
    }

    /// Body mass in kilograms.
    pub fn body_mass(&self, body_id: usize) -> Option<f64> {
        if body_id >= self.nbody() {
            return None;
        }
        self.scalar_at(self.model().body_mass, body_id)
    }

    /// Body mass including descendants, in kilograms.
    pub fn body_subtreemass(&self, body_id: usize) -> Option<f64> {
        if body_id >= self.nbody() {
            return None;
        }
        self.scalar_at(self.model().body_subtreemass, body_id)
    }

    /// Diagonal body inertia in the body's inertial frame (kg m^2).
    pub fn body_inertia(&self, body_id: usize) -> Option<[f64; 3]> {
        if body_id >= self.nbody() {
            return None;
        }
        self.arr3_at(self.model().body_inertia, body_id)
    }

    /// Center of mass in the body frame (m).
    pub fn body_ipos(&self, body_id: usize) -> Option<[f64; 3]> {
        if body_id >= self.nbody() {
            return None;
        }
        self.arr3_at(self.model().body_ipos, body_id)
    }

    /// Orientation of the inertia frame in the body frame (quat).
    pub fn body_iquat(&self, body_id: usize) -> Option<[f64; 4]> {
        if body_id >= self.nbody() {
            return None;
        }
        self.arr4_at(self.model().body_iquat, body_id)
    }

    /// Joint type enum.
    pub fn joint_type(&self, joint_id: usize) -> Option<i32> {
        if joint_id >= self.njnt() {
            return None;
        }
        self.int_at(self.model().jnt_type, joint_id)
    }

    /// Body that owns `joint_id`.
    pub fn joint_bodyid(&self, joint_id: usize) -> Option<usize> {
        if joint_id >= self.njnt() {
            return None;
        }
        let value = self.int_at(self.model().jnt_bodyid, joint_id)?;
        usize::try_from(value).ok()
    }

    /// Start address of `joint_id` in `qpos`.
    pub fn joint_qposadr(&self, joint_id: usize) -> Option<usize> {
        if joint_id >= self.njnt() {
            return None;
        }
        let value = self.int_at(self.model().jnt_qposadr, joint_id)?;
        usize::try_from(value).ok()
    }

    /// Start address of `joint_id` in `qvel`.
    pub fn joint_dofadr(&self, joint_id: usize) -> Option<usize> {
        if joint_id >= self.njnt() {
            return None;
        }
        let value = self.int_at(self.model().jnt_dofadr, joint_id)?;
        usize::try_from(value).ok()
    }

    /// Whether `joint_id` has limits enabled.
    pub fn joint_limited(&self, joint_id: usize) -> Option<bool> {
        if joint_id >= self.njnt() {
            return None;
        }
        let pointer = self.model().jnt_limited;
        if pointer.is_null() {
            return None;
        }
        // SAFETY: `joint_id` is within `njnt`, and `jnt_limited` is one byte
        // per joint.
        Some(unsafe { *pointer.add(joint_id) })
    }

    /// Joint range `[min, max]`.
    pub fn joint_range(&self, joint_id: usize) -> Option<[f64; 2]> {
        if joint_id >= self.njnt() {
            return None;
        }
        let pointer = self.model().jnt_range;
        if pointer.is_null() {
            return None;
        }
        let mut out = [0.0; 2];
        // SAFETY: `joint_id` is within `njnt`, and `jnt_range` holds two
        // values per joint.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.add(joint_id * 2),
                out.as_mut_ptr(),
                2,
            );
        }
        Some(out)
    }

    /// Joint axis in the child body frame.
    pub fn joint_axis(&self, joint_id: usize) -> Option<[f64; 3]> {
        if joint_id >= self.njnt() {
            return None;
        }
        self.arr3_at(self.model().jnt_axis, joint_id)
    }

    /// Body that owns `geom_id`.
    pub fn geom_bodyid(&self, geom_id: usize) -> Option<usize> {
        if geom_id >= self.ngeom() {
            return None;
        }
        let value = self.int_at(self.model().geom_bodyid, geom_id)?;
        usize::try_from(value).ok()
    }

    /// Number of meshes.
    pub fn nmesh(&self) -> usize {
        count(self.model().nmesh)
    }

    /// Mesh data id for a geom, if it uses a mesh.
    pub fn geom_dataid(&self, geom_id: usize) -> Option<usize> {
        if geom_id >= self.ngeom() {
            return None;
        }
        let value = self.int_at(self.model().geom_dataid, geom_id)?;
        usize::try_from(value).ok()
    }

    /// Mesh source center stored by MuJoCo after principal-axis alignment.
    pub fn mesh_pos(&self, mesh_id: usize) -> Option<[f64; 3]> {
        if mesh_id >= self.nmesh() {
            return None;
        }
        self.arr3_at(self.model().mesh_pos, mesh_id)
    }

    /// Mesh source orientation stored by MuJoCo after principal-axis
    /// alignment.
    pub fn mesh_quat(&self, mesh_id: usize) -> Option<[f64; 4]> {
        if mesh_id >= self.nmesh() {
            return None;
        }
        self.arr4_at(self.model().mesh_quat, mesh_id)
    }

    /// Copy all vertices of `mesh_id` in the compiled mesh frame.
    pub fn mesh_vertices(&self, mesh_id: usize) -> Option<Vec<[f64; 3]>> {
        if mesh_id >= self.nmesh() {
            return None;
        }
        let count = self.int_at(self.model().mesh_vertnum, mesh_id)?;
        let count = usize::try_from(count).ok()?;
        let start = self.int_at(self.model().mesh_vertadr, mesh_id)?;
        let start = usize::try_from(start).ok()?;
        let pointer = self.model().mesh_vert;
        if count == 0 {
            return Some(Vec::new());
        }
        if pointer.is_null() {
            return None;
        }
        // SAFETY: `start..start+count` are valid indices into `mesh_vert`
        // (3 floats per vertex) for a compiled mesh.
        let slice = unsafe {
            std::slice::from_raw_parts(pointer.add(start * 3), count * 3)
        };
        let mut vertices = Vec::with_capacity(count);
        for chunk in slice.chunks_exact(3) {
            vertices.push([
                f64::from(chunk[0]),
                f64::from(chunk[1]),
                f64::from(chunk[2]),
            ]);
        }
        Some(vertices)
    }

    /// Geom type enum.
    pub fn geom_type(&self, geom_id: usize) -> Option<i32> {
        if geom_id >= self.ngeom() {
            return None;
        }
        self.int_at(self.model().geom_type, geom_id)
    }

    /// Geom group.
    pub fn geom_group(&self, geom_id: usize) -> Option<i32> {
        if geom_id >= self.ngeom() {
            return None;
        }
        self.int_at(self.model().geom_group, geom_id)
    }

    /// Geom contact dimensionality.
    pub fn geom_condim(&self, geom_id: usize) -> Option<i32> {
        if geom_id >= self.ngeom() {
            return None;
        }
        self.int_at(self.model().geom_condim, geom_id)
    }

    /// Geom sliding, spin, and rolling friction.
    pub fn geom_friction(&self, geom_id: usize) -> Option<[f64; 3]> {
        if geom_id >= self.ngeom() {
            return None;
        }
        self.arr3_at(self.model().geom_friction, geom_id)
    }

    /// Geom local axis-aligned bounding box center and half-size.
    pub fn geom_aabb(&self, geom_id: usize) -> Option<[f64; 6]> {
        if geom_id >= self.ngeom() {
            return None;
        }
        let pointer = self.model().geom_aabb;
        if pointer.is_null() {
            return None;
        }
        let mut out = [0.0; 6];
        // SAFETY: `geom_id` is within `ngeom` and `geom_aabb` holds 6 values
        // per geom.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.add(geom_id * 6),
                out.as_mut_ptr(),
                6,
            );
        }
        Some(out)
    }

    /// Geom contact margin.
    pub fn geom_margin(&self, geom_id: usize) -> Option<f64> {
        if geom_id >= self.ngeom() {
            return None;
        }
        self.scalar_at(self.model().geom_margin, geom_id)
    }

    /// Predefined geom pair first geom id.
    pub fn pair_geom1(&self, pair_id: usize) -> Option<usize> {
        if pair_id >= self.npair() {
            return None;
        }
        let value = self.int_at(self.model().pair_geom1, pair_id)?;
        usize::try_from(value).ok()
    }

    /// Predefined geom pair second geom id.
    pub fn pair_geom2(&self, pair_id: usize) -> Option<usize> {
        if pair_id >= self.npair() {
            return None;
        }
        let value = self.int_at(self.model().pair_geom2, pair_id)?;
        usize::try_from(value).ok()
    }

    /// Predefined geom pair contact dimensionality.
    pub fn pair_dim(&self, pair_id: usize) -> Option<i32> {
        if pair_id >= self.npair() {
            return None;
        }
        self.int_at(self.model().pair_dim, pair_id)
    }

    /// Predefined geom pair friction.
    pub fn pair_friction(&self, pair_id: usize) -> Option<[f64; 5]> {
        if pair_id >= self.npair() {
            return None;
        }
        let pointer = self.model().pair_friction;
        if pointer.is_null() {
            return None;
        }
        let mut out = [0.0; 5];
        // SAFETY: `pair_id` is within `npair` and `pair_friction` holds 5
        // values per pair.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.add(pair_id * 5),
                out.as_mut_ptr(),
                5,
            );
        }
        Some(out)
    }

    /// Excluded body-pair signature.
    pub fn exclude_signature(&self, exclude_id: usize) -> Option<i32> {
        if exclude_id >= self.nexclude() {
            return None;
        }
        self.int_at(self.model().exclude_signature, exclude_id)
    }

    /// Joint controlled by `actuator_id`, if the actuator uses a joint
    /// transmission.
    pub fn actuator_joint(&self, actuator_id: usize) -> Option<usize> {
        if actuator_id >= self.nactuator() {
            return None;
        }
        let pointer = self.model().actuator_trnid;
        if pointer.is_null() {
            return None;
        }
        // SAFETY: `actuator_id` is within `nactuator` and `actuator_trnid`
        // holds 2 integers per actuator.
        let value = unsafe { *pointer.add(actuator_id * 2) };
        usize::try_from(value).ok()
    }
}

/// A safe, owned wrapper around a MuJoCo data buffer created for one model.
pub struct MujocoData {
    raw: *mut mjData,
    model_raw: *const mjModel,
}

impl fmt::Debug for MujocoData {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MujocoData")
            .field("time", &self.time())
            .field("ncon", &self.ncon())
            .finish()
    }
}

impl Drop for MujocoData {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `raw` was returned by `mj_makeData` and is not used
            // after this drop.
            unsafe { mj_deleteData(self.raw) };
        }
    }
}

/// One copied contact sample from MuJoCo.
#[derive(Debug, Clone, Copy)]
pub struct ContactSample {
    /// First geom id, if not a flex contact.
    pub geom1: Option<usize>,
    /// Second geom id, if not a flex contact.
    pub geom2: Option<usize>,
    /// Signed distance; negative means penetration.
    pub dist: f64,
    /// Contact point in world coordinates.
    pub pos: [f64; 3],
    /// Contact normal in world coordinates.
    pub normal: [f64; 3],
    /// Contact dimensionality.
    pub dim: usize,
    /// Contact friction coefficients.
    pub friction: [f64; 5],
    /// Contact force/torque in the contact frame.
    pub force: [f64; 6],
    /// MuJoCo contact exclusion flag.
    pub exclude: i32,
    /// Whether the contact is active in the solver.
    pub active: bool,
}

impl MujocoData {
    /// Allocate simulation data for `model`.
    pub fn new(model: &MujocoModel) -> Result<Self, String> {
        // SAFETY: `model.raw` is a valid compiled model.
        let raw = unsafe { mj_makeData(model.raw) };
        if raw.is_null() {
            return Err("mj_makeData returned null".to_owned());
        }
        Ok(Self {
            raw,
            model_raw: model.raw,
        })
    }

    fn assert_model(&self, model: &MujocoModel) {
        assert!(
            std::ptr::eq(self.model_raw, model.raw),
            "MuJoCo model/data mismatch"
        );
    }

    /// Reset to `qpos0` with zero velocity and recompute derived state.
    pub fn reset(&mut self, model: &MujocoModel) {
        self.assert_model(model);
        // SAFETY: model and data are valid and paired.
        unsafe {
            mj_resetData(model.raw, self.raw);
            mj_forward(model.raw, self.raw);
        }
    }

    /// Recompute position and velocity dependent quantities without stepping.
    pub fn forward(&mut self, model: &MujocoModel) {
        self.assert_model(model);
        // SAFETY: model and data are valid and paired.
        unsafe { mj_forward(model.raw, self.raw) };
    }

    /// Advance physics by one model timestep.
    pub fn step(&mut self, model: &MujocoModel) {
        self.assert_model(model);
        // SAFETY: model and data are valid and paired.
        unsafe { mj_step(model.raw, self.raw) };
    }

    /// Current simulation time in seconds.
    pub fn time(&self) -> f64 {
        // SAFETY: `self.raw` was allocated by `mj_makeData` and is non-null.
        unsafe { (*self.raw).time }
    }

    /// Number of detected contacts, active and inactive.
    pub fn ncon(&self) -> usize {
        // SAFETY: `self.raw` was allocated by `mj_makeData` and is non-null.
        count(unsafe { (*self.raw).ncon as i64 })
    }

    fn slice<'a>(
        &'a self,
        model: &'a MujocoModel,
        pointer: *mut f64,
        length: usize,
    ) -> &'a [f64] {
        self.assert_model(model);
        if length == 0 {
            return &[];
        }
        assert!(!pointer.is_null(), "MuJoCo data buffer is null");
        // SAFETY: the pointer belongs to `self.raw` and has `length` elements
        // for the paired model; the returned slice is tied to `&self` and
        // `&model`.
        unsafe { std::slice::from_raw_parts(pointer, length) }
    }

    /// Generalized positions.
    pub fn qpos<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).qpos };
        self.slice(model, pointer, model.nq())
    }

    /// Generalized velocities.
    pub fn qvel<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).qvel };
        self.slice(model, pointer, model.nv())
    }

    /// Actuator controls.
    pub fn ctrl<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).ctrl };
        self.slice(model, pointer, model.nu())
    }

    /// Actuator forces produced on the last step.
    ///
    /// For the joint actuators used by simbot, one force output corresponds
    /// to one scalar control.
    pub fn actuator_force<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).actuator_force };
        self.slice(model, pointer, model.nu())
    }

    /// Set one actuator control. Runtime scenes have zero actuators; this is
    /// used by test fixtures and later control layers.
    pub fn set_ctrl(&mut self, model: &MujocoModel, index: usize, value: f64) {
        self.assert_model(model);
        assert!(
            index < model.nu(),
            "actuator index {index} out of range (nu={})",
            model.nu()
        );
        // SAFETY: `index` is within `nu` and `self.raw` is valid.
        unsafe { *(*self.raw).ctrl.add(index) = value };
    }

    /// Body frame positions in world coordinates (3 values per body).
    pub fn xpos<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).xpos };
        self.slice(model, pointer, model.nbody() * 3)
    }

    /// Body frame orientations in world coordinates (4 values per body,
    /// MuJoCo quaternion order `w, x, y, z`).
    pub fn xquat<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).xquat };
        self.slice(model, pointer, model.nbody() * 4)
    }

    /// Body frame rotation matrices in world coordinates (9 values per body,
    /// row-major local-to-world).
    pub fn xmat<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).xmat };
        self.slice(model, pointer, model.nbody() * 9)
    }

    /// Body center-of-mass positions in world coordinates (3 per body).
    pub fn xipos<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).xipos };
        self.slice(model, pointer, model.nbody() * 3)
    }

    /// Body inertia-frame rotation matrices in world coordinates (9 per body).
    pub fn ximat<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).ximat };
        self.slice(model, pointer, model.nbody() * 9)
    }

    /// Geom frame positions in world coordinates (3 per geom).
    pub fn geom_xpos<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).geom_xpos };
        self.slice(model, pointer, model.ngeom() * 3)
    }

    /// Geom frame rotation matrices in world coordinates (9 per geom).
    pub fn geom_xmat<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).geom_xmat };
        self.slice(model, pointer, model.ngeom() * 9)
    }

    fn arr3_from_slice(slice: &[f64], index: usize) -> Option<[f64; 3]> {
        let start = index.checked_mul(3)?;
        let values = slice.get(start..start + 3)?;
        Some([values[0], values[1], values[2]])
    }

    fn arr9_from_slice(slice: &[f64], index: usize) -> Option<[[f64; 3]; 3]> {
        let start = index.checked_mul(9)?;
        let values = slice.get(start..start + 9)?;
        Some([
            [values[0], values[1], values[2]],
            [values[3], values[4], values[5]],
            [values[6], values[7], values[8]],
        ])
    }

    /// World position of a body frame.
    pub fn body_position(
        &self,
        model: &MujocoModel,
        body_id: usize,
    ) -> Option<[f64; 3]> {
        Self::arr3_from_slice(self.xpos(model), body_id)
    }

    /// World orientation quaternion of a body frame (`w, x, y, z`).
    pub fn body_orientation_quat(
        &self,
        model: &MujocoModel,
        body_id: usize,
    ) -> Option<[f64; 4]> {
        let start = body_id.checked_mul(4)?;
        let values = self.xquat(model).get(start..start + 4)?;
        Some([values[0], values[1], values[2], values[3]])
    }

    /// World rotation matrix of a body frame (local to world, row-major).
    pub fn body_rotation(
        &self,
        model: &MujocoModel,
        body_id: usize,
    ) -> Option<[[f64; 3]; 3]> {
        Self::arr9_from_slice(self.xmat(model), body_id)
    }

    /// World center-of-mass position of a body.
    pub fn body_com_position(
        &self,
        model: &MujocoModel,
        body_id: usize,
    ) -> Option<[f64; 3]> {
        Self::arr3_from_slice(self.xipos(model), body_id)
    }

    /// World inertia-frame rotation of a body (row-major).
    pub fn body_inertia_rotation(
        &self,
        model: &MujocoModel,
        body_id: usize,
    ) -> Option<[[f64; 3]; 3]> {
        Self::arr9_from_slice(self.ximat(model), body_id)
    }

    /// World position of a geom frame.
    pub fn geom_position(
        &self,
        model: &MujocoModel,
        geom_id: usize,
    ) -> Option<[f64; 3]> {
        Self::arr3_from_slice(self.geom_xpos(model), geom_id)
    }

    /// World rotation matrix of a geom frame (row-major).
    pub fn geom_rotation(
        &self,
        model: &MujocoModel,
        geom_id: usize,
    ) -> Option<[[f64; 3]; 3]> {
        Self::arr9_from_slice(self.geom_xmat(model), geom_id)
    }

    /// 6D velocity `[angular, linear]` of a body frame in world orientation.
    pub fn body_velocity(
        &self,
        model: &MujocoModel,
        body_id: usize,
    ) -> Option<[f64; 6]> {
        self.assert_model(model);
        if body_id >= model.nbody() {
            return None;
        }
        let mut result = [0.0; 6];
        // SAFETY: model and data are valid, `body_id` is in range, and
        // `mj_objectVelocity` writes 6 values.
        unsafe {
            mj_objectVelocity(
                model.raw,
                self.raw,
                mjtObj_mjOBJ_XBODY as c_int,
                body_id as c_int,
                result.as_mut_ptr(),
                0,
            );
        }
        Some(result)
    }

    /// Copy all detected contacts, including contact forces.
    pub fn contacts(&self, model: &MujocoModel) -> Vec<ContactSample> {
        self.assert_model(model);
        let ncon = self.ncon();
        if ncon == 0 {
            return Vec::new();
        }
        // SAFETY: `self.raw` is valid; `contact` is non-null when `ncon > 0`.
        let pointer = unsafe { (*self.raw).contact };
        if pointer.is_null() {
            return Vec::new();
        }
        // SAFETY: `contact` points to `ncon` initialized contacts.
        let contacts = unsafe { std::slice::from_raw_parts(pointer, ncon) };
        contacts
            .iter()
            .enumerate()
            .map(|(index, contact)| {
                let mut force = [0.0; 6];
                // SAFETY: `index` is within `ncon`; model and data are valid.
                unsafe {
                    mj_contactForce(
                        model.raw,
                        self.raw,
                        index as c_int,
                        force.as_mut_ptr(),
                    );
                }
                ContactSample {
                    geom1: usize::try_from(contact.geom[0]).ok(),
                    geom2: usize::try_from(contact.geom[1]).ok(),
                    dist: contact.dist,
                    pos: contact.pos,
                    normal: [
                        contact.frame[0],
                        contact.frame[1],
                        contact.frame[2],
                    ],
                    dim: count(contact.dim as i64),
                    friction: contact.friction,
                    force,
                    exclude: contact.exclude,
                    active: contact.efc_address >= 0,
                }
            })
            .collect()
    }
}

fn count(value: mjtSize) -> usize {
    usize::try_from(value).unwrap_or(0)
}

fn split_list(value: &str) -> Vec<String> {
    if value.is_empty() {
        Vec::new()
    } else {
        value.split(LIST_SEPARATOR).map(ToOwned::to_owned).collect()
    }
}

fn join_for_display(values: &[String]) -> String {
    if values.is_empty() {
        "none".to_owned()
    } else {
        values.join(", ")
    }
}
