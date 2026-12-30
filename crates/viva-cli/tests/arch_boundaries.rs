//! Enforces Viva's strictly unidirectional 8-crate dependency DAG (zero upward or cyclic imports).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[test]
fn enforce_unidirectional_crate_layering() {
    // Allowed direct internal `viva-*` dependencies for each workspace crate:
    let allowed: HashMap<&str, &[&str]> = HashMap::from([
        ("viva-apple-sys", &[][..]),
        ("viva-timeline", &[][..]),
        ("viva-effects", &["viva-timeline", "viva-apple-sys"][..]),
        ("viva-coreai", &["viva-apple-sys"][..]),
        (
            "viva-render",
            &["viva-apple-sys", "viva-timeline", "viva-effects"][..],
        ),
        (
            "viva-acp",
            &[
                "viva-apple-sys",
                "viva-timeline",
                "viva-effects",
                "viva-coreai",
                "viva-render",
            ][..],
        ),
        (
            "viva-cli",
            &[
                "viva-apple-sys",
                "viva-timeline",
                "viva-effects",
                "viva-coreai",
                "viva-render",
                "viva-acp",
            ][..],
        ),
        (
            "viva-app",
            &[
                "viva-apple-sys",
                "viva-timeline",
                "viva-effects",
                "viva-coreai",
                "viva-render",
                "viva-acp",
            ][..],
        ),
    ]);

    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");

    for (&crate_name, &permitted_deps) in &allowed {
        let toml_path = workspace_root
            .join("crates")
            .join(crate_name)
            .join("Cargo.toml");
        let content = fs::read_to_string(&toml_path)
            .unwrap_or_else(|e| panic!("Failed to read {}: {e}", toml_path.display()));

        // Forbidden UI leakage check: non-app crates must NEVER depend on `gpui`
        if crate_name != "viva-app" {
            assert!(
                !content.contains("gpui"),
                "Architecture violation: '{crate_name}' must never depend on gpui!"
            );
        }

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("viva-")
                && let Some((dep_name, _)) = trimmed.split_once('.')
            {
                let dep = dep_name.trim();
                assert!(
                    permitted_deps.contains(&dep),
                    "Architecture DAG violation: '{crate_name}' is not allowed to depend on '{dep}'. Permitted: {permitted_deps:?}"
                );
            }
        }
    }
}
