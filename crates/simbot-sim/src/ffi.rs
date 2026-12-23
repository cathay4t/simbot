//! Sole unsafe FFI boundary for MuJoCo.
//!
//! Bindings are generated from the installed MuJoCo 4.x headers at build time.
//! All other modules in the workspace access MuJoCo, offscreen EGL, and glutin
//! context creation through the safe wrappers in this module; no other file
//! contains `unsafe`.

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
    os::raw::{c_char, c_int, c_void},
    path::Path,
    sync::Arc,
};

use egui_glow::glow::{self, HasContext};
use glutin::{
    config::Config as GlutinConfig,
    context::{ContextAttributesBuilder, NotCurrentContext},
    display::{Display as GlutinDisplay, GlDisplay},
    surface::{Surface as GlutinSurface, SurfaceAttributes, WindowSurface},
};
use glutin_egl_sys::egl;
use raw_window_handle::RawWindowHandle;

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
/// MuJoCo geom type constant for a sphere.
pub const GEOM_SPHERE: i32 = mjtGeom_mjGEOM_SPHERE as i32;
/// MuJoCo geom type constant for a capsule.
pub const GEOM_CAPSULE: i32 = mjtGeom_mjGEOM_CAPSULE as i32;
/// MuJoCo geom type constant for an ellipsoid.
pub const GEOM_ELLIPSOID: i32 = mjtGeom_mjGEOM_ELLIPSOID as i32;
/// MuJoCo geom type constant for a box.
pub const GEOM_BOX: i32 = mjtGeom_mjGEOM_BOX as i32;
/// MuJoCo geom type constant for a mesh.
pub const GEOM_MESH: i32 = mjtGeom_mjGEOM_MESH as i32;

/// MuJoCo fixed camera type.
pub const CAMERA_FIXED: i32 = mjtCamera__mjCAMERA_FIXED as i32;
/// MuJoCo free camera type.
pub const CAMERA_FREE: i32 = mjtCamera__mjCAMERA_FREE as i32;
/// MuJoCo scene category mask for all model elements.
pub const CATEGORY_ALL: i32 = mjtCatBit__mjCAT_ALL as i32;
/// MuJoCo offscreen framebuffer selector.
pub const FRAMEBUFFER_OFFSCREEN: i32 = mjtFramebuffer__mjFB_OFFSCREEN as i32;
/// MuJoCo window framebuffer selector.
pub const FRAMEBUFFER_WINDOW: i32 = mjtFramebuffer__mjFB_WINDOW as i32;
/// MuJoCo font scale used by render contexts.
pub const FONT_SCALE_150: i32 = mjtFontScale__mjFONTSCALE_150 as i32;
/// MuJoCo affine actuator bias type (position servos).
pub const BIAS_AFFINE: i32 = mjtBias_mjBIAS_AFFINE as i32;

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

// SAFETY: a compiled MuJoCo model is immutable after loading. simbot never
// mutates it, and MuJoCo's read-only visualization and kinematics routines may
// safely read the same model from multiple threads while each thread owns its
// own `mjData`.
unsafe impl Send for MujocoModel {}
unsafe impl Sync for MujocoModel {}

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
        } else if object_type == mjtObj_mjOBJ_KEY {
            self.nkey()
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

    /// All geom names in model order, with a stable fallback for unnamed
    /// geoms.
    pub fn geom_names(&self) -> Vec<String> {
        (0..self.ngeom())
            .map(|geom| {
                self.geom_name(geom)
                    .unwrap_or_else(|| format!("geom {geom}"))
            })
            .collect()
    }

    /// Set one geom's sliding, torsional, and rolling friction in place.
    ///
    /// The exclusive `&mut self` borrow guarantees no physics or rendering
    /// reader is using the model while the friction array is rewritten.
    pub fn set_geom_friction(
        &mut self,
        geom_id: usize,
        friction: [f64; 3],
    ) -> bool {
        if geom_id >= self.ngeom()
            || !friction
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        {
            return false;
        }
        let pointer = self.model().geom_friction;
        if pointer.is_null() {
            return false;
        }
        // SAFETY: `geom_id` is within `ngeom` and MuJoCo allocates three
        // friction values per geom.
        unsafe {
            let slot = pointer.add(geom_id * 3);
            slot.add(0).write(friction[0]);
            slot.add(1).write(friction[1]);
            slot.add(2).write(friction[2]);
        }
        true
    }

    /// True when two models have the same structural layout, so an `mjData`
    /// buffer can be copied between them with `mjv_copyData`.
    pub(crate) fn same_layout(&self, other: &Self) -> bool {
        let left = self.model();
        let right = other.model();
        left.nq == right.nq
            && left.nv == right.nv
            && left.nu == right.nu
            && left.na == right.na
            && left.nbody == right.nbody
            && left.njnt == right.njnt
            && left.ngeom == right.ngeom
            && left.nsite == right.nsite
            && left.ncam == right.ncam
            && left.nlight == right.nlight
            && left.ntex == right.ntex
            && left.nmat == right.nmat
            && left.nmesh == right.nmesh
            && left.nmeshvert == right.nmeshvert
            && left.nmeshface == right.nmeshface
            && left.nkey == right.nkey
            && left.npair == right.npair
            && left.nexclude == right.nexclude
            && left.opt.timestep == right.opt.timestep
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

    /// Actuator bias type.
    pub fn actuator_biastype(&self, actuator_id: usize) -> Option<i32> {
        if actuator_id >= self.nactuator() {
            return None;
        }
        self.int_at(self.model().actuator_biastype, actuator_id)
    }

    /// Actuator control range `[min, max]`.
    pub fn actuator_ctrl_range(&self, actuator_id: usize) -> Option<[f64; 2]> {
        if actuator_id >= self.nu() {
            return None;
        }
        let pointer = self.model().actuator_ctrlrange;
        if pointer.is_null() {
            return None;
        }
        let mut out = [0.0; 2];
        // SAFETY: `actuator_id` is within `nu`, and `actuator_ctrlrange`
        // holds two values per actuator control.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.add(actuator_id * 2),
                out.as_mut_ptr(),
                2,
            );
        }
        Some(out)
    }

    /// Actuator force range `[min, max]`.
    pub fn actuator_force_range(&self, actuator_id: usize) -> Option<[f64; 2]> {
        if actuator_id >= self.nu() {
            return None;
        }
        let pointer = self.model().actuator_forcerange;
        if pointer.is_null() {
            return None;
        }
        let mut out = [0.0; 2];
        // SAFETY: `actuator_id` is within `nu`, and `actuator_forcerange`
        // holds two values per actuator control.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.add(actuator_id * 2),
                out.as_mut_ptr(),
                2,
            );
        }
        Some(out)
    }

    /// Position-actuator proportional gain from `actuator_gainprm`.
    ///
    /// The runtime robot uses scalar affine position actuators, whose first
    /// gain parameter is the joint-space stiffness.
    pub fn actuator_gain(&self, actuator_id: usize) -> Option<f64> {
        if actuator_id >= self.nu() {
            return None;
        }
        let pointer = self.model().actuator_gainprm;
        if pointer.is_null() {
            return None;
        }
        // SAFETY: `actuator_id` is within `nu`; `actuator_gainprm` contains
        // `nu * mjNGAIN` values, and element zero is the scalar gain.
        Some(unsafe { *pointer.add(actuator_id * mjNGAIN as usize) })
    }

    /// Velocity damping magnitude from `actuator_biasprm[2]`.
    pub fn actuator_velocity_damping(&self, actuator_id: usize) -> Option<f64> {
        if actuator_id >= self.nu() {
            return None;
        }
        let pointer = self.model().actuator_biasprm;
        if pointer.is_null() {
            return None;
        }
        // For an affine position actuator, bias parameters are laid out as
        // `[0, -kp, -kv, ...]`; the velocity coefficient is index two.
        // SAFETY: `actuator_id` is within `nu`; `actuator_biasprm` contains
        // `nu * mjNBIAS` values and index two is the velocity coefficient.
        Some(unsafe { -*pointer.add(actuator_id * mjNBIAS as usize + 2) })
    }

    /// Find a camera id by name.
    pub fn find_camera(&self, name: &str) -> Option<usize> {
        self.find_object(mjtObj_mjOBJ_CAMERA, name)
    }

    /// Return a camera name.
    pub fn camera_name(&self, id: usize) -> Option<String> {
        self.object_name(mjtObj_mjOBJ_CAMERA, id)
    }

    /// Body that owns `camera_id`.
    pub fn camera_bodyid(&self, camera_id: usize) -> Option<usize> {
        if camera_id >= self.ncam() {
            return None;
        }
        let value = self.int_at(self.model().cam_bodyid, camera_id)?;
        usize::try_from(value).ok()
    }

    /// Vertical field of view of `camera_id` in degrees.
    pub fn camera_fovy_deg(&self, camera_id: usize) -> Option<f64> {
        if camera_id >= self.ncam() {
            return None;
        }
        self.scalar_at(self.model().cam_fovy, camera_id)
    }

    /// Camera position in its body frame.
    pub fn camera_pos(&self, camera_id: usize) -> Option<[f64; 3]> {
        if camera_id >= self.ncam() {
            return None;
        }
        self.arr3_at(self.model().cam_pos, camera_id)
    }

    /// Body position in its parent frame.
    pub fn body_pos(&self, body_id: usize) -> Option<[f64; 3]> {
        if body_id >= self.nbody() {
            return None;
        }
        self.arr3_at(self.model().body_pos, body_id)
    }

    /// Body orientation in its parent frame (`w, x, y, z`).
    pub fn body_quat(&self, body_id: usize) -> Option<[f64; 4]> {
        if body_id >= self.nbody() {
            return None;
        }
        self.arr4_at(self.model().body_quat, body_id)
    }

    /// Reference generalized position for `joint_id` (the scalar `qpos0`
    /// value for hinge and slide joints).
    pub fn joint_qpos0(&self, joint_id: usize) -> Option<f64> {
        let qposadr = self.joint_qposadr(joint_id)?;
        let pointer = self.model().qpos0;
        if pointer.is_null() {
            return None;
        }
        self.scalar_at(pointer, qposadr)
    }

    /// Geom contact type bitmask.
    pub fn geom_contype(&self, geom_id: usize) -> Option<i32> {
        if geom_id >= self.ngeom() {
            return None;
        }
        self.int_at(self.model().geom_contype, geom_id)
    }

    /// Geom contact affinity bitmask.
    pub fn geom_conaffinity(&self, geom_id: usize) -> Option<i32> {
        if geom_id >= self.ngeom() {
            return None;
        }
        self.int_at(self.model().geom_conaffinity, geom_id)
    }

    /// Body pair excluded from collision checking.
    pub fn exclude_body_pair(
        &self,
        exclude_id: usize,
    ) -> Option<(usize, usize)> {
        let signature = self.exclude_signature(exclude_id)? as u32;
        let first = usize::try_from(signature >> 16).ok()?;
        let second = usize::try_from(signature & 0xffff).ok()?;
        Some((first, second))
    }

    /// Copy this compiled model into a new independent allocation.
    pub fn copy(&self) -> Result<Self, String> {
        // SAFETY: `self.raw` is a valid compiled model; `mj_copyModel` with a
        // null destination allocates a new model owned by the caller.
        let raw = unsafe { mj_copyModel(std::ptr::null_mut(), self.raw) };
        if raw.is_null() {
            return Err("mj_copyModel returned null".to_owned());
        }
        Ok(Self { raw })
    }

    /// Number of keyframes.
    pub fn nkey(&self) -> usize {
        count(self.model().nkey)
    }

    /// Find a keyframe id by name.
    pub fn find_keyframe(&self, name: &str) -> Option<usize> {
        self.find_object(mjtObj_mjOBJ_KEY, name)
    }

    /// Return a keyframe name.
    pub fn keyframe_name(&self, id: usize) -> Option<String> {
        self.object_name(mjtObj_mjOBJ_KEY, id)
    }

    /// Copy the full `qpos` vector of keyframe `id`.
    pub fn keyframe_qpos(&self, id: usize) -> Option<Vec<f64>> {
        if id >= self.nkey() {
            return None;
        }
        let nq = self.nq();
        if nq == 0 {
            return Some(Vec::new());
        }
        let pointer = self.model().key_qpos;
        if pointer.is_null() {
            return None;
        }
        // SAFETY: `key_qpos` holds `nkey * nq` values and `id < nkey`.
        let slice =
            unsafe { std::slice::from_raw_parts(pointer.add(id * nq), nq) };
        Some(slice.to_vec())
    }

    /// Copy the model's default `qpos0` vector.
    pub fn qpos0(&self) -> Vec<f64> {
        let nq = self.nq();
        if nq == 0 {
            return Vec::new();
        }
        let pointer = self.model().qpos0;
        if pointer.is_null() {
            return Vec::new();
        }
        // SAFETY: `qpos0` holds `nq` values.
        unsafe { std::slice::from_raw_parts(pointer, nq) }.to_vec()
    }
}

/// A safe, owned wrapper around a MuJoCo data buffer created for one model.
pub struct MujocoData {
    raw: *mut mjData,
    model_raw: *const mjModel,
}

// SAFETY: `MujocoData` has unique ownership of its `mjData` allocation and
// exposes no aliases. MuJoCo does not require `mjData` to stay on its creating
// thread; moving unique ownership between threads is sound as long as no two
// threads access the same buffer concurrently (enforced by `&mut self`/single
// owner). `MujocoData` is intentionally not `Sync`.
unsafe impl Send for MujocoData {}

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

    /// Reset to a model keyframe and recompute derived state.
    pub fn reset_keyframe(&mut self, model: &MujocoModel, key_id: usize) {
        self.assert_model(model);
        assert!(
            key_id < model.nkey(),
            "keyframe index {key_id} out of range (nkey={})",
            model.nkey()
        );
        // SAFETY: model and data are valid and paired, and `key_id` is in
        // range.
        unsafe {
            mj_resetDataKeyframe(model.raw, self.raw, key_id as c_int);
            mj_forward(model.raw, self.raw);
        }
    }

    /// Recompute position and velocity dependent quantities without stepping.
    pub fn forward(&mut self, model: &MujocoModel) {
        self.assert_model(model);
        // SAFETY: model and data are valid and paired.
        unsafe { mj_forward(model.raw, self.raw) };
    }

    /// Set one joint's generalized position and clear its velocity without
    /// stepping.
    ///
    /// This is an explicit setup-only path for initial cube state. The control
    /// runtime never calls it after the first control tick.
    pub fn set_joint_qpos_for_setup(
        &mut self,
        model: &MujocoModel,
        joint_id: usize,
        values: &[f64],
    ) -> Result<(), String> {
        self.assert_model(model);
        let joint_type = model
            .joint_type(joint_id)
            .ok_or_else(|| format!("joint {joint_id} is out of range"))?;
        let (qpos_count, dof_count) = match joint_type {
            JOINT_FREE => (7, 6),
            JOINT_BALL => (4, 3),
            JOINT_SLIDE | JOINT_HINGE => (1, 1),
            other => {
                return Err(format!(
                    "joint {joint_id} has unsupported type {other}"
                ));
            }
        };
        if values.len() != qpos_count {
            return Err(format!(
                "joint {joint_id} expects {qpos_count} qpos values, got {}",
                values.len()
            ));
        }
        if !values.iter().all(|value| value.is_finite()) {
            return Err(format!(
                "joint {joint_id} setup qpos contains non-finite values"
            ));
        }
        let mut normalized = values.to_vec();
        if joint_type == JOINT_BALL {
            let norm =
                values.iter().map(|value| value * value).sum::<f64>().sqrt();
            if !norm.is_finite() || norm <= 0.5 {
                return Err(format!(
                    "joint {joint_id} quaternion norm {norm} is invalid"
                ));
            }
            for value in &mut normalized {
                *value /= norm;
            }
        }
        let qpos_adr = model
            .joint_qposadr(joint_id)
            .ok_or_else(|| format!("joint {joint_id} has no qpos address"))?;
        let dof_adr = model
            .joint_dofadr(joint_id)
            .ok_or_else(|| format!("joint {joint_id} has no dof address"))?;
        if qpos_adr + qpos_count > model.nq()
            || dof_adr + dof_count > model.nv()
        {
            return Err(format!("joint {joint_id} state exceeds model layout"));
        }
        // SAFETY: the qpos/dof addresses and widths were checked against the
        // paired model, `normalized` has the exact joint qpos width, and
        // `self.raw` is valid for that model.
        unsafe {
            let qpos = (*self.raw).qpos.add(qpos_adr);
            for (index, value) in normalized.iter().enumerate() {
                qpos.add(index).write(*value);
            }
            let qvel = (*self.raw).qvel.add(dof_adr);
            for index in 0..dof_count {
                qvel.add(index).write(0.0);
            }
        }
        Ok(())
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

    /// Bias generalized force (gravity, Coriolis, and centrifugal terms).
    pub fn qfrc_bias<'a>(&'a self, model: &'a MujocoModel) -> &'a [f64] {
        self.assert_model(model);
        // SAFETY: `self.raw` is valid.
        let pointer = unsafe { (*self.raw).qfrc_bias };
        self.slice(model, pointer, model.nv())
    }

    /// Set one actuator control.
    ///
    /// The M4 runtime reaches this only through [`crate::World::write_controls`]
    /// after policy and safety filtering. Direct calls outside that path are
    /// limited to M1 calibration/test fixtures.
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

    /// Copy the simulation/visualization state from another data buffer that
    /// uses the same model.
    pub fn copy_from(&mut self, model: &MujocoModel, source: &MujocoData) {
        self.assert_model(model);
        source.assert_model(model);
        // SAFETY: both data buffers belong to `model`, and MuJoCo's
        // `mjv_copyData` copies state and visualization fields between them.
        unsafe {
            mjv_copyData(self.raw, model.raw, source.raw);
        }
    }

    /// Copy visualization/state fields from a data buffer allocated for a
    /// structurally identical model copy.
    ///
    /// This lets the interactive viewer keep an immutable render model while
    /// the physics model remains exclusively owned by the simulation thread.
    pub fn copy_visual_from_model(
        &mut self,
        model: &MujocoModel,
        source_model: &MujocoModel,
        source: &MujocoData,
    ) -> Result<(), String> {
        if !std::ptr::eq(self.model_raw, model.raw) {
            return Err("MuJoCo destination model/data mismatch".to_owned());
        }
        if !std::ptr::eq(source.model_raw, source_model.raw) {
            return Err("MuJoCo source model/data mismatch".to_owned());
        }
        if !model.same_layout(source_model) {
            return Err(
                "MuJoCo source and destination models differ in layout"
                    .to_owned(),
            );
        }
        // SAFETY: both data buffers are valid. Check the allocated buffer
        // sizes before calling `mjv_copyData`, which requires equal sizes.
        let (dest_buffer, dest_arena) =
            unsafe { ((*self.raw).nbuffer, (*self.raw).narena) };
        let (source_buffer, source_arena) =
            unsafe { ((*source.raw).nbuffer, (*source.raw).narena) };
        if dest_buffer != source_buffer || dest_arena != source_arena {
            return Err(
                "MuJoCo source and destination data layouts differ".to_owned()
            );
        }
        // SAFETY: `model` and `source_model` have identical layouts and both
        // data buffers match; `mjv_copyData` copies state and visualization
        // fields between them.
        unsafe {
            mjv_copyData(self.raw, model.raw, source.raw);
        }
        Ok(())
    }

    /// Scalar generalized position of a hinge or slide joint.
    pub fn joint_position(
        &self,
        model: &MujocoModel,
        joint_id: usize,
    ) -> Option<f64> {
        let adr = model.joint_qposadr(joint_id)?;
        self.qpos(model).get(adr).copied()
    }

    /// Scalar generalized velocity of a hinge or slide joint.
    pub fn joint_velocity(
        &self,
        model: &MujocoModel,
        joint_id: usize,
    ) -> Option<f64> {
        let adr = model.joint_dofadr(joint_id)?;
        self.qvel(model).get(adr).copied()
    }

    fn cam_arr3(
        &self,
        model: &MujocoModel,
        camera_id: usize,
    ) -> Option<[f64; 3]> {
        self.assert_model(model);
        if camera_id >= model.ncam() {
            return None;
        }
        let mut out = [0.0; 3];
        // SAFETY: `self.raw` is valid and `camera_id` is in range; `cam_xpos`
        // holds three values per camera.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (*self.raw).cam_xpos.add(camera_id * 3),
                out.as_mut_ptr(),
                3,
            );
        }
        Some(out)
    }

    /// Camera position in world coordinates.
    pub fn camera_position(
        &self,
        model: &MujocoModel,
        camera_id: usize,
    ) -> Option<[f64; 3]> {
        self.cam_arr3(model, camera_id)
    }

    /// Camera orientation in world coordinates (row-major, local-to-world).
    pub fn camera_rotation(
        &self,
        model: &MujocoModel,
        camera_id: usize,
    ) -> Option<[[f64; 3]; 3]> {
        self.assert_model(model);
        if camera_id >= model.ncam() {
            return None;
        }
        let mut values = [0.0; 9];
        // SAFETY: `self.raw` is valid and `camera_id` is in range; `cam_xmat`
        // holds nine values per camera.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (*self.raw).cam_xmat.add(camera_id * 9),
                values.as_mut_ptr(),
                9,
            );
        }
        Some([
            [values[0], values[1], values[2]],
            [values[3], values[4], values[5]],
            [values[6], values[7], values[8]],
        ])
    }
}

/// Exclusive owned copy of MuJoCo data referencing an immutable shared model.
///
/// The type is safe to move between threads: there is exactly one owner of the
/// copied `mjData`, and the `mjModel` is never mutated after loading.
pub struct MujocoSnapshot {
    model: Arc<MujocoModel>,
    data: MujocoData,
}

// SAFETY: `MujocoSnapshot` has unique ownership of its `mjData`; `MujocoModel`
// is immutable and `Send + Sync`. No aliases to the raw data pointer exist.
unsafe impl Send for MujocoSnapshot {}

impl MujocoSnapshot {
    /// Copy `source` into a new snapshot using `model`.
    pub fn new(
        model: Arc<MujocoModel>,
        source: &MujocoData,
    ) -> Result<Self, String> {
        let mut data = MujocoData::new(&model)?;
        data.copy_from(&model, source);
        Ok(Self { model, data })
    }

    /// Create a snapshot that pairs copied state from `source` with a
    /// structurally identical, dedicated render model.
    pub fn new_visual(
        render_model: Arc<MujocoModel>,
        source_model: &MujocoModel,
        source: &MujocoData,
    ) -> Result<Self, String> {
        let mut data = MujocoData::new(&render_model)?;
        data.copy_visual_from_model(&render_model, source_model, source)?;
        Ok(Self {
            model: render_model,
            data,
        })
    }

    /// Borrow the immutable model.
    pub fn model(&self) -> &MujocoModel {
        &self.model
    }

    /// Clone the shared model handle.
    pub fn model_arc(&self) -> Arc<MujocoModel> {
        Arc::clone(&self.model)
    }

    /// Borrow the snapshot data.
    pub fn data(&self) -> &MujocoData {
        &self.data
    }

    /// Mutably borrow the snapshot data (used by visualization updates).
    pub fn data_mut(&mut self) -> &mut MujocoData {
        &mut self.data
    }

    /// Replace the snapshot state with `source`.
    pub fn refresh_from(&mut self, source: &MujocoData) {
        self.data.copy_from(&self.model, source);
    }
}

/// Free-camera parameters for viewer rendering (never used for perception).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeCamera {
    /// Look-at point in world coordinates (m).
    pub lookat: [f64; 3],
    /// Distance from the look-at point (m).
    pub distance: f64,
    /// Azimuth in degrees.
    pub azimuth: f64,
    /// Elevation in degrees.
    pub elevation: f64,
    /// Whether to use an orthographic projection.
    pub orthographic: bool,
}

impl Default for FreeCamera {
    fn default() -> Self {
        Self {
            lookat: [0.0, -0.20, -0.02],
            distance: 1.80,
            azimuth: -110.0,
            elevation: -20.0,
            orthographic: false,
        }
    }
}

/// Interactive camera actions matching MuJoCo's viewer controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraAction {
    /// Orbit vertically.
    RotateVertical,
    /// Orbit horizontally.
    RotateHorizontal,
    /// Pan vertically.
    MoveVertical,
    /// Pan horizontally.
    MoveHorizontal,
    /// Zoom in or out.
    Zoom,
}

impl CameraAction {
    fn raw(self) -> c_int {
        match self {
            Self::RotateVertical => mjtMouse__mjMOUSE_ROTATE_V as c_int,
            Self::RotateHorizontal => mjtMouse__mjMOUSE_ROTATE_H as c_int,
            Self::MoveVertical => mjtMouse__mjMOUSE_MOVE_V as c_int,
            Self::MoveHorizontal => mjtMouse__mjMOUSE_MOVE_H as c_int,
            Self::Zoom => mjtMouse__mjMOUSE_ZOOM as c_int,
        }
    }
}

/// Safe stateful free camera driven by `mjv_moveCamera`.
pub struct FreeCameraController {
    raw: mjvCamera,
}

impl FreeCameraController {
    /// Start from MuJoCo's default free camera for `model`.
    pub fn new(model: &MujocoModel) -> Self {
        // SAFETY: zeroed POD is initialized by the default initializers.
        let mut raw = unsafe { std::mem::zeroed() };
        // SAFETY: `model` is valid and `raw` is a valid output.
        unsafe {
            mjv_defaultCamera(&mut raw);
            mjv_defaultFreeCamera(model.raw, &mut raw);
        }
        Self { raw }
    }

    /// Replace the camera with explicit parameters.
    pub fn set(&mut self, camera: FreeCamera) {
        self.raw.type_ = CAMERA_FREE as c_int;
        self.raw.fixedcamid = -1;
        self.raw.trackbodyid = -1;
        self.raw.lookat = camera.lookat;
        self.raw.distance = camera.distance;
        self.raw.azimuth = camera.azimuth;
        self.raw.elevation = camera.elevation;
        self.raw.orthographic = c_int::from(camera.orthographic);
    }

    /// Current camera parameters.
    pub fn get(&self) -> FreeCamera {
        FreeCamera {
            lookat: self.raw.lookat,
            distance: self.raw.distance,
            azimuth: self.raw.azimuth,
            elevation: self.raw.elevation,
            orthographic: self.raw.orthographic != 0,
        }
    }

    /// Apply one orbit/pan/zoom delta in MuJoCo's normalized viewport units.
    pub fn move_by(
        &mut self,
        model: &MujocoModel,
        action: CameraAction,
        reldx: f64,
        reldy: f64,
    ) {
        // SAFETY: `model` is valid and `self.raw` is an initialized free
        // camera.
        unsafe {
            mjv_moveCamera(
                model.raw,
                action.raw(),
                reldx,
                reldy,
                &mut self.raw,
            );
        }
    }
}

/// Safe owner of a MuJoCo visualization scene and render options.
pub struct RenderScene {
    scene: mjvScene,
    option: mjvOption,
}

impl RenderScene {
    /// Allocate a scene for `model` with room for `max_geoms` geoms.
    pub fn new(model: &MujocoModel, max_geoms: i32) -> Self {
        // SAFETY: zeroed POD structures are valid inputs to the default
        // initializers, which initialize every field.
        let mut scene = unsafe { std::mem::zeroed() };
        let mut option = unsafe { std::mem::zeroed() };
        // SAFETY: model is valid and the structures are properly initialized.
        unsafe {
            mjv_defaultScene(&mut scene);
            mjv_defaultOption(&mut option);
            mjv_makeScene(model.raw, &mut scene, max_geoms as c_int);
        }
        Self { scene, option }
    }

    /// Enable or disable visualization of one geom group.
    pub fn set_geom_group_visible(&mut self, group: usize, visible: bool) {
        if let Some(slot) = self.option.geomgroup.get_mut(group) {
            *slot = u8::from(visible);
        }
    }

    /// Restore MuJoCo's default visualization options.
    pub fn reset_default_option(&mut self) {
        // SAFETY: `self.option` is a valid allocated option structure.
        unsafe { mjv_defaultOption(&mut self.option) };
    }

    /// Number of geoms currently in the abstract scene.
    pub fn ngeom(&self) -> usize {
        usize::try_from(self.scene.ngeom).unwrap_or(0)
    }

    /// Update the scene from a fixed model camera.
    pub fn update_fixed_camera(
        &mut self,
        model: &MujocoModel,
        data: &mut MujocoData,
        camera_id: usize,
    ) -> Result<(), String> {
        if camera_id >= model.ncam() {
            return Err(format!(
                "camera index {camera_id} out of range (ncam={})",
                model.ncam()
            ));
        }
        // SAFETY: zeroed POD is initialized by the following field writes.
        let mut camera: mjvCamera = unsafe { std::mem::zeroed() };
        camera.type_ = CAMERA_FIXED as c_int;
        camera.fixedcamid = camera_id as c_int;
        self.update(model, data, &mut camera);
        Ok(())
    }

    /// Update the scene from a free debug camera.
    pub fn update_free_camera(
        &mut self,
        model: &MujocoModel,
        data: &mut MujocoData,
        camera: FreeCamera,
    ) {
        let mut controller = FreeCameraController::new(model);
        controller.set(camera);
        self.update(model, data, &mut controller.raw);
    }

    /// Update the scene from an interactive free-camera controller.
    pub fn update_free_camera_controller(
        &mut self,
        model: &MujocoModel,
        data: &mut MujocoData,
        camera: &mut FreeCameraController,
    ) {
        self.update(model, data, &mut camera.raw);
    }

    fn update(
        &mut self,
        model: &MujocoModel,
        data: &mut MujocoData,
        camera: &mut mjvCamera,
    ) {
        data.assert_model(model);
        // SAFETY: model and data are paired and valid; `mjv_updateScene`
        // reads them and writes into the allocated abstract scene.
        unsafe {
            mjv_updateScene(
                model.raw,
                data.raw,
                &self.option,
                std::ptr::null(),
                camera,
                CATEGORY_ALL as c_int,
                &mut self.scene,
            );
        }
    }
}

impl Drop for RenderScene {
    fn drop(&mut self) {
        // SAFETY: `self.scene` was initialized by `mjv_makeScene` and is not
        // used after this drop.
        unsafe { mjv_freeScene(&mut self.scene) };
    }
}

fn mjr_rect(viewport: [i32; 4]) -> mjrRect {
    mjrRect {
        left: viewport[0],
        bottom: viewport[1],
        width: viewport[2],
        height: viewport[3],
    }
}

/// Safe owner of a MuJoCo OpenGL render context.
pub struct RenderContext {
    context: Box<mjrContext>,
}

impl RenderContext {
    /// Create a render context for `model` using the current OpenGL context.
    pub fn new(model: &MujocoModel) -> Result<Self, String> {
        // SAFETY: `mjrContext` is POD and `mjr_defaultContext` initializes it.
        let mut context: Box<mjrContext> =
            Box::new(unsafe { std::mem::zeroed() });
        // SAFETY: an OpenGL context is current on this thread; `model` and
        // `context` are valid.
        unsafe {
            mjr_defaultContext(&mut *context);
            mjr_makeContext(model.raw, &mut *context, FONT_SCALE_150);
        }
        if context.glInitialized == 0 {
            return Err(
                "MuJoCo render context did not initialize OpenGL".to_owned()
            );
        }
        Ok(Self { context })
    }

    /// Resize the offscreen color/depth buffers.
    pub fn resize_offscreen(
        &mut self,
        width: usize,
        height: usize,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("offscreen size must be non-zero".to_owned());
        }
        let width = i32::try_from(width)
            .map_err(|_| "offscreen width is too large".to_owned())?;
        let height = i32::try_from(height)
            .map_err(|_| "offscreen height is too large".to_owned())?;
        // SAFETY: `self.context` was created by `mjr_makeContext` and the
        // dimensions are positive.
        unsafe {
            mjr_resizeOffscreen(width, height, &mut *self.context);
        }
        Ok(())
    }

    /// Select the offscreen framebuffer.
    pub fn select_offscreen(&mut self) {
        // SAFETY: `self.context` is valid.
        unsafe {
            mjr_setBuffer(FRAMEBUFFER_OFFSCREEN, &mut *self.context);
        }
    }

    /// Select the window framebuffer.
    pub fn select_window(&mut self) {
        // SAFETY: `self.context` is valid.
        unsafe {
            mjr_setBuffer(FRAMEBUFFER_WINDOW, &mut *self.context);
        }
    }

    /// Clear any pending OpenGL error flags before rendering.
    fn clear_gl_errors() {
        // SAFETY: `mjr_getError` is a pure wrapper around `glGetError`.
        unsafe { while mjr_getError() != 0 {} }
    }

    /// Render `scene` to the selected framebuffer and finish GL commands.
    pub fn render(&mut self, viewport: [i32; 4], scene: &mut RenderScene) {
        if viewport[2] <= 0 || viewport[3] <= 0 {
            return;
        }
        Self::clear_gl_errors();
        let rect = mjr_rect(viewport);
        // SAFETY: the context, scene, and viewport are valid; an OpenGL
        // context must be current on the calling thread.
        unsafe {
            mjr_render(rect, &mut scene.scene, &*self.context);
            mjr_finish();
        }
    }

    /// Read RGB8 pixels from the current framebuffer (bottom-up rows).
    pub fn read_pixels(&self, viewport: [i32; 4]) -> Result<Vec<u8>, String> {
        if viewport[2] <= 0 || viewport[3] <= 0 {
            return Err("readback viewport must be positive".to_owned());
        }
        let width = viewport[2] as usize;
        let height = viewport[3] as usize;
        let mut rgb = vec![0_u8; width * height * 3];
        let rect = mjr_rect(viewport);
        // SAFETY: `rgb` has room for the viewport and `self.context` is valid.
        unsafe {
            mjr_readPixels(
                rgb.as_mut_ptr(),
                std::ptr::null_mut(),
                rect,
                &*self.context,
            );
            mjr_finish();
        }
        let error = unsafe { mjr_getError() };
        if error != 0 {
            return Err(format!(
                "OpenGL error 0x{error:04x} while reading rendered pixels"
            ));
        }
        Ok(rgb)
    }
}

impl Drop for RenderContext {
    fn drop(&mut self) {
        // SAFETY: `self.context` was initialized by `mjr_makeContext` and is
        // not used after this drop. The caller must have its GL context
        // current when dropping.
        unsafe { mjr_freeContext(&mut *self.context) };
    }
}

const EGL_PLATFORM_SURFACELESS_MESA: u32 = 0x31DD;

fn load_egl() -> Result<(libloading::Library, egl::Egl), String> {
    let mut failures = Vec::new();
    for name in ["libEGL.so.1", "libEGL.so"] {
        // SAFETY: loading a system library and symbol pointers; the library is
        // returned and kept alive alongside the function table.
        let library = match unsafe { libloading::Library::new(name) } {
            Ok(library) => library,
            Err(error) => {
                failures.push(format!("{name}: {error}"));
                continue;
            }
        };
        let get_proc = unsafe {
            library
                .get::<
                    unsafe extern "system" fn(*const c_void) -> *const c_void,
                >(b"eglGetProcAddress\0")
                .ok()
                .map(|symbol| *symbol)
        };
        let table = egl::Egl::load_with(|symbol| {
            let c_name = format!("{symbol}\0");
            // SAFETY: `library` is alive for the duration of this loop and
            // the requested symbol string is NUL-terminated.
            if let Ok(symbol_ptr) =
                unsafe { library.get::<*const c_void>(c_name.as_bytes()) }
            {
                return *symbol_ptr;
            }
            match get_proc {
                Some(function) => unsafe {
                    function(symbol.as_ptr().cast::<c_void>())
                },
                None => std::ptr::null(),
            }
        });
        return Ok((library, table));
    }
    Err(format!("failed to load EGL ({})", failures.join("; ")))
}

/// Surfaceless EGL OpenGL context for headless offscreen rendering.
///
/// Mesa's `EGL_PLATFORM_SURFACELESS_MESA` works on servers without X11 or
/// Wayland. If the surfaceless-context extension is unavailable, a 1x1 pbuffer
/// is created as a fallback.
pub struct SurfacelessEglContext {
    _library: libloading::Library,
    egl: egl::Egl,
    display: egl::types::EGLDisplay,
    context: egl::types::EGLContext,
    surface: egl::types::EGLSurface,
}

impl SurfacelessEglContext {
    /// Create and make current a surfaceless OpenGL 3.3 compatibility context.
    pub fn new() -> Result<Self, String> {
        let (library, egl) = load_egl()?;
        let display = if egl.GetPlatformDisplay.is_loaded() {
            // SAFETY: EGL 1.5 platform display query with the Mesa
            // surfaceless platform and no attributes.
            unsafe {
                egl.GetPlatformDisplay(
                    EGL_PLATFORM_SURFACELESS_MESA,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                )
            }
        } else if egl.GetPlatformDisplayEXT.is_loaded() {
            // SAFETY: extension equivalent of the 1.5 query above.
            unsafe {
                egl.GetPlatformDisplayEXT(
                    EGL_PLATFORM_SURFACELESS_MESA,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                )
            }
        } else {
            return Err(
                "EGL does not expose eglGetPlatformDisplay; cannot create a \
                 surfaceless context"
                    .to_owned(),
            );
        };
        if display.is_null() {
            return Err(format!(
                "eglGetPlatformDisplay(SURFACELESS) failed (0x{:04x})",
                unsafe { egl.GetError() }
            ));
        }
        let mut major = 0;
        let mut minor = 0;
        // SAFETY: `display` was returned by EGL and is valid.
        if unsafe { egl.Initialize(display, &mut major, &mut minor) } == 0 {
            return Err(format!("eglInitialize failed (0x{:04x})", unsafe {
                egl.GetError()
            }));
        }
        // SAFETY: EGL display is initialized; bind the desktop OpenGL API.
        if unsafe { egl.BindAPI(egl::OPENGL_API) } == 0 {
            return Err(format!(
                "eglBindAPI(OpenGL) failed (0x{:04x})",
                unsafe { egl.GetError() }
            ));
        }
        let config_attributes = [
            egl::SURFACE_TYPE as i32,
            egl::PBUFFER_BIT as i32,
            egl::RENDERABLE_TYPE as i32,
            egl::OPENGL_BIT as i32,
            egl::RED_SIZE as i32,
            8,
            egl::GREEN_SIZE as i32,
            8,
            egl::BLUE_SIZE as i32,
            8,
            egl::ALPHA_SIZE as i32,
            8,
            egl::DEPTH_SIZE as i32,
            24,
            egl::STENCIL_SIZE as i32,
            8,
            egl::NONE as i32,
        ];
        let mut config = std::ptr::null();
        let mut config_count = 0;
        // SAFETY: attribute list is NUL-terminated and output pointers valid.
        let chosen = unsafe {
            egl.ChooseConfig(
                display,
                config_attributes.as_ptr(),
                &mut config,
                1,
                &mut config_count,
            )
        };
        if chosen == 0 || config_count == 0 {
            return Err(format!("eglChooseConfig failed (0x{:04x})", unsafe {
                egl.GetError()
            }));
        }
        let context_attributes = [
            egl::CONTEXT_MAJOR_VERSION as i32,
            3,
            egl::CONTEXT_MINOR_VERSION as i32,
            3,
            egl::CONTEXT_OPENGL_PROFILE_MASK as i32,
            egl::CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT as i32,
            egl::NONE as i32,
        ];
        // SAFETY: display/config are valid and the context attribute list is
        // NUL-terminated.
        let mut context = unsafe {
            egl.CreateContext(
                display,
                config,
                egl::NO_CONTEXT,
                context_attributes.as_ptr(),
            )
        };
        if context.is_null() {
            // Fallback to a driver-default OpenGL context if 3.3 compatibility
            // was rejected.
            let default_attributes = [egl::NONE as i32];
            // SAFETY: same as above with a minimal attribute list.
            context = unsafe {
                egl.CreateContext(
                    display,
                    config,
                    egl::NO_CONTEXT,
                    default_attributes.as_ptr(),
                )
            };
        }
        if context.is_null() {
            return Err(format!(
                "eglCreateContext failed (0x{:04x})",
                unsafe { egl.GetError() }
            ));
        }
        let mut egl_context = Self {
            _library: library,
            egl,
            display,
            context,
            surface: egl::NO_SURFACE,
        };
        if let Err(error) = egl_context.make_current() {
            // Fallback: attach a 1x1 pbuffer instead of a surfaceless context.
            let surface_attributes = [
                egl::WIDTH as i32,
                1,
                egl::HEIGHT as i32,
                1,
                egl::NONE as i32,
            ];
            // SAFETY: display and config are valid; attributes are terminated.
            let surface = unsafe {
                egl_context.egl.CreatePbufferSurface(
                    egl_context.display,
                    config,
                    surface_attributes.as_ptr(),
                )
            };
            if surface.is_null() {
                return Err(format!(
                    "{error}; 1x1 pbuffer fallback failed (0x{:04x})",
                    unsafe { egl_context.egl.GetError() }
                ));
            }
            egl_context.surface = surface;
            egl_context.make_current()?;
        }
        Ok(egl_context)
    }

    /// Make this context current on the calling thread.
    pub fn make_current(&self) -> Result<(), String> {
        let surface = if self.surface.is_null() {
            egl::NO_SURFACE
        } else {
            self.surface
        };
        // SAFETY: display and context are owned and valid; `surface` is either
        // no surface (with EGL_KHR_surfaceless_context) or our pbuffer.
        let ok = unsafe {
            self.egl
                .MakeCurrent(self.display, surface, surface, self.context)
        };
        if ok == 0 {
            return Err(format!("eglMakeCurrent failed (0x{:04x})", unsafe {
                self.egl.GetError()
            }));
        }
        Ok(())
    }
}

impl Drop for SurfacelessEglContext {
    fn drop(&mut self) {
        // SAFETY: all handles are owned by this context and valid.
        unsafe {
            let _ = self.egl.MakeCurrent(
                self.display,
                egl::NO_SURFACE,
                egl::NO_SURFACE,
                egl::NO_CONTEXT,
            );
            if !self.context.is_null() {
                let _ = self.egl.DestroyContext(self.display, self.context);
            }
            if !self.surface.is_null() {
                let _ = self.egl.DestroySurface(self.display, self.surface);
            }
            if !self.display.is_null() {
                let _ = self.egl.Terminate(self.display);
            }
        }
    }
}

/// Create a glutin OpenGL context, keeping the unsafe call inside FFI.
pub fn create_glutin_context(
    display: &GlutinDisplay,
    config: &GlutinConfig,
    raw_window_handle: Option<RawWindowHandle>,
) -> Result<NotCurrentContext, String> {
    let attributes = ContextAttributesBuilder::new()
        .with_profile(glutin::context::GlProfile::Compatibility)
        .with_context_api(glutin::context::ContextApi::OpenGl(Some(
            glutin::context::Version::new(3, 3),
        )))
        .build(raw_window_handle);
    // SAFETY: the display and config are live glutin objects and the raw
    // window handle, when supplied, belongs to a live window.
    unsafe { display.create_context(config, &attributes) }
        .map_err(|error| format!("creating OpenGL context: {error}"))
}

/// Create a glutin window surface, keeping the unsafe call inside FFI.
pub fn create_glutin_window_surface(
    display: &GlutinDisplay,
    config: &GlutinConfig,
    attributes: SurfaceAttributes<WindowSurface>,
) -> Result<GlutinSurface<WindowSurface>, String> {
    // SAFETY: the display/config are live and `attributes` were built for a
    // live window.
    unsafe { display.create_window_surface(config, &attributes) }
        .map_err(|error| format!("creating window surface: {error}"))
}

/// Build a glow context from a live glutin display (for egui and GL resets).
pub fn create_glow_context(display: &GlutinDisplay) -> Arc<glow::Context> {
    // SAFETY: `display` is a live glutin display; all queried symbol names are
    // valid OpenGL entry points valid for the current context.
    let context = unsafe {
        glow::Context::from_loader_function(|symbol| {
            let symbol = CString::new(symbol).expect("GL symbol has no NUL");
            display.get_proc_address(&symbol)
        })
    };
    Arc::new(context)
}

/// Reset the GL polygon mode before egui paints over the MuJoCo frame.
///
/// `mjr_render` can leave wireframe polygon mode enabled.
pub fn reset_gl_polygon_fill(gl: &glow::Context) {
    // SAFETY: `gl` is the live OpenGL context used by the viewer window.
    unsafe {
        gl.polygon_mode(glow::FRONT_AND_BACK, glow::FILL);
    }
}

/// Clear the window and reset the GL state egui may have changed before
/// MuJoCo renders the next frame.
pub fn prepare_gl_for_mujoco(gl: &glow::Context) {
    // SAFETY: `gl` is the live OpenGL context used by the viewer window.
    unsafe {
        gl.use_program(None);
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
        gl.clear_color(0.06, 0.06, 0.07, 1.0);
        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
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
