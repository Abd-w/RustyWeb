//! Gives the Windows program its icon and the details that its properties show.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icon.ico");

    // The resource compiler comes with Windows, so only a build that runs there can do this.
    #[cfg(windows)]
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|system| system == "windows") {
        let result = winresource::WindowsResource::new()
            .set_icon("assets/icon.ico")
            .set("ProductName", "RustyWeb")
            // The task manager shows this as the name of the program.
            .set("FileDescription", "RustyWeb")
            .set("OriginalFilename", "rustyweb.exe")
            .compile();
        if let Err(error) = result {
            println!("cargo:warning=the program has no icon: {error}");
        }
    }
}
