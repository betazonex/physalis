//! Smoke tests for the installed command-line entry point.

use std::process::Command;

#[test]
fn help_and_version_are_available() {
    for (flag, expected) in [
        ("--help", "Usage: physalis-cli"),
        (
            "--version",
            concat!("physalis-cli ", env!("CARGO_PKG_VERSION")),
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_physalis-cli"))
            .arg(flag)
            .output()
            .expect("the CLI binary should start");

        assert!(output.status.success(), "{flag} failed");
        let stdout = String::from_utf8(output.stdout).expect("CLI output should be UTF-8");
        assert!(
            stdout.contains(expected),
            "unexpected {flag} output: {stdout}"
        );
    }
}
