//! Generate MuJoCo C bindings from the installed development headers.
//!
//! MuJoCo is discovered through pkg-config so the header used by bindgen and
//! the shared library linked into the binary come from the same installation.

use std::{
    env,
    path::{Path, PathBuf},
};

const LIST_SEPARATOR: &str = "\u{1f}";

fn main() {
    println!("cargo:rerun-if-env-changed=MUJOCO_INCLUDE");

    let library = pkg_config::Config::new().probe("mujoco").unwrap_or_else(|error| {
        panic!(
            "MuJoCo development files not found through pkg-config: {error}. \
             Install MuJoCo 4.x or set PKG_CONFIG_PATH"
        )
    });

    let major = library.version.split('.').next().unwrap_or_default();
    if major != "4" {
        panic!(
            "simbot requires MuJoCo 4.x, but pkg-config reported {}",
            library.version
        );
    }

    let mut include_candidates = Vec::new();
    if let Some(include) = env::var_os("MUJOCO_INCLUDE") {
        include_candidates.push(PathBuf::from(include));
    }
    include_candidates.extend(library.include_paths.iter().cloned());

    let header = include_candidates
        .iter()
        .find_map(|include| find_header(include))
        .or_else(|| find_header(Path::new("/usr/include")))
        .unwrap_or_else(|| {
            panic!(
                "mujoco/mujoco.h not found under {:?}; set MUJOCO_INCLUDE",
                include_candidates
            )
        });
    println!("cargo:rerun-if-changed={}", header.path.display());

    let mut builder = bindgen::Builder::default()
        .header(header.path.to_string_lossy())
        .allowlist_type("mj.*")
        .allowlist_type("mjt.*")
        .allowlist_type("mjs.*")
        .allowlist_type("mjv.*")
        .allowlist_type("mjr.*")
        .allowlist_function("mj_.*")
        .allowlist_function("mjs_.*")
        .allowlist_function("mju_.*")
        .allowlist_function("mjv_.*")
        .allowlist_function("mjr_.*")
        .allowlist_var("mj.*")
        .allowlist_var("mjt.*")
        .layout_tests(false)
        .rust_edition(bindgen::RustEdition::Edition2024);

    let mut clang_include_roots = include_candidates;
    clang_include_roots.push(header.include_root);
    clang_include_roots.sort();
    clang_include_roots.dedup();
    for include in clang_include_roots {
        builder = builder.clang_arg(format!("-I{}", include.display()));
    }

    let bindings = builder
        .generate()
        .expect("failed to generate MuJoCo bindings from installed headers");

    let output =
        PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"))
            .join("mujoco_bindings.rs");
    bindings
        .write_to_file(output)
        .expect("failed to write generated MuJoCo bindings");

    println!(
        "cargo:rustc-env=SIMBOT_MUJOCO_PKG_VERSION={}",
        library.version
    );
    println!(
        "cargo:rustc-env=SIMBOT_MUJOCO_INCLUDE_PATHS={}",
        join_list(&library.include_paths)
    );
    println!(
        "cargo:rustc-env=SIMBOT_MUJOCO_LIBRARY_PATHS={}",
        join_list(&library.link_paths)
    );
    println!(
        "cargo:rustc-env=SIMBOT_MUJOCO_LIBRARIES={}",
        library.libs.join(LIST_SEPARATOR)
    );
}

fn join_list(paths: &[PathBuf]) -> String {
    paths
        .iter()
        .map(|path| path.to_string_lossy())
        .collect::<Vec<_>>()
        .join(LIST_SEPARATOR)
}

struct HeaderLocation {
    path: PathBuf,
    include_root: PathBuf,
}

fn find_header(include: &Path) -> Option<HeaderLocation> {
    let direct = include.join("mujoco").join("mujoco.h");
    if direct.is_file() {
        return Some(HeaderLocation {
            path: direct,
            include_root: include.to_path_buf(),
        });
    }

    let nested = include.join("mujoco.h");
    if nested.is_file() {
        let include_root = include.parent().unwrap_or(include).to_path_buf();
        return Some(HeaderLocation {
            path: nested,
            include_root,
        });
    }

    None
}
